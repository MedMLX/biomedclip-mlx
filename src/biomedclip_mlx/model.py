"""Pure MLX implementation of Microsoft BiomedCLIP (ViT-B/16 + PubMedBERT-256)."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

import mlx.core as _mlx_core
import mlx.nn as nn
import numpy as np
from medmlx_core.errors import AssetNotReadyError
from medmlx_core.precision_tiers import Precision, parse_precision, precision_layers
from medmlx_core.typing import MlxRuntime
from numpy.typing import NDArray

from biomedclip_mlx.precision import prepare_runtime

if TYPE_CHECKING:
    from mlx.core import array

_mx: MlxRuntime = cast(MlxRuntime, _mlx_core)

EMBED_DIM = 512
VISION_DIM = 768
VISION_HEADS = 12
VISION_LAYERS = 12
VISION_MLP = 3072
PATCH_SIZE = 16
NUM_PATCHES = (224 // PATCH_SIZE) ** 2

TEXT_VOCAB = 30522
TEXT_DIM = 768
TEXT_HEADS = 12
TEXT_LAYERS = 12
TEXT_MLP = 3072
TEXT_MAX_POS = 512
TEXT_PROJ_HIDDEN = 640


def _layer_classes(
    precision: Precision,
) -> tuple[type[nn.Linear], type[nn.Conv2d], type[nn.LayerNorm], Callable[[array], array]]:
    """Return layer constructors and GELU matching ``precision``."""
    if precision != "fast-bf16":
        return nn.Linear, nn.Conv2d, nn.LayerNorm, nn.gelu
    layers = precision_layers(nn, mx=_mx)
    gelu_layer = cast("Callable[[], Callable[[array], array]]", layers.gelu)()
    return (
        cast(type[nn.Linear], layers.linear),
        cast(type[nn.Conv2d], layers.conv2d),
        cast(type[nn.LayerNorm], layers.layer_norm),
        gelu_layer,
    )


def _is_bf16_weight(target: str) -> bool:
    """Whether ``target`` is a backbone projection cast to bfloat16 under ``fast-bf16``.

    Embeddings, LayerNorms, final projection heads (``vision.head_proj``,
    ``text.proj0``, ``text.proj2``), and ``logit_scale`` stay float32.
    """
    if target.startswith("vision.patch_proj."):
        return True
    if target.startswith("vision.blocks."):
        return (
            ".attn.qkv." in target
            or ".attn.proj." in target
            or ".fc1." in target
            or ".fc2." in target
        )
    if target.startswith("text.layers."):
        return any(
            token in target
            for token in (".q.", ".k.", ".v.", ".attn_out.", ".ffn_in.", ".ffn_out.")
        )
    return False


class _ViTAttention(nn.Module):
    def __init__(
        self,
        dim: int = VISION_DIM,
        num_heads: int = VISION_HEADS,
        *,
        linear_cls: type[nn.Linear] = nn.Linear,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = linear_cls(dim, dim * 3, bias=True)
        self.proj = linear_cls(dim, dim, bias=True)

    def __call__(self, x: array) -> array:
        b, n, c = x.shape
        qkv = _mx.reshape(self.qkv(x), (b, n, 3, self.num_heads, self.head_dim))
        q = _mx.transpose(qkv[:, :, 0], (0, 2, 1, 3))
        k = _mx.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = _mx.transpose(qkv[:, :, 2], (0, 2, 1, 3))
        out = _mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.proj(_mx.reshape(_mx.transpose(out, (0, 2, 1, 3)), (b, n, c)))


class _ViTBlock(nn.Module):
    def __init__(
        self,
        dim: int = VISION_DIM,
        mlp_dim: int = VISION_MLP,
        *,
        linear_cls: type[nn.Linear] = nn.Linear,
        norm_cls: type[nn.LayerNorm] = nn.LayerNorm,
        gelu_fn: Callable[[array], array] = nn.gelu,
    ) -> None:
        super().__init__()
        self.norm1 = norm_cls(dim, eps=1e-6)
        self.attn = _ViTAttention(dim=dim, linear_cls=linear_cls)
        self.norm2 = norm_cls(dim, eps=1e-6)
        self.fc1 = linear_cls(dim, mlp_dim, bias=True)
        self.fc2 = linear_cls(mlp_dim, dim, bias=True)
        self._gelu = gelu_fn

    def __call__(self, x: array) -> array:
        x = x + self.attn(self.norm1(x))
        h = self.fc2(self._gelu(self.fc1(self.norm2(x))))
        return x + h


class VisionTower(nn.Module):
    """timm ViT-B/16 (224x224) with linear projection to 512-D embeddings."""

    def __init__(self, *, precision: Precision = "source-fp32") -> None:
        super().__init__()
        linear_cls, conv2d_cls, norm_cls, gelu_fn = _layer_classes(precision)
        self.cls_token = _mx.zeros((1, 1, VISION_DIM), dtype=_mx.float32)
        self.pos_embed = _mx.zeros((1, NUM_PATCHES + 1, VISION_DIM), dtype=_mx.float32)
        self.patch_proj = conv2d_cls(3, VISION_DIM, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.blocks = [
            _ViTBlock(linear_cls=linear_cls, norm_cls=norm_cls, gelu_fn=gelu_fn)
            for _ in range(VISION_LAYERS)
        ]
        self.norm = norm_cls(VISION_DIM, eps=1e-6)
        self.head_proj = nn.Linear(VISION_DIM, EMBED_DIM, bias=False)

    def __call__(self, images: array) -> array:
        """Encode ``(B, 224, 224, 3)`` normalized images to unnormalized FP32 512-D vectors."""
        x = self.patch_proj(images)
        b, h, w, c = x.shape
        x = _mx.reshape(x, (b, h * w, c))
        cls = _mx.broadcast_to(self.cls_token, (b, 1, c))
        x = _mx.concatenate([cls, x], axis=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head_proj(x[:, 0, :])


class _BertLayer(nn.Module):
    def __init__(
        self,
        *,
        linear_cls: type[nn.Linear] = nn.Linear,
        norm_cls: type[nn.LayerNorm] = nn.LayerNorm,
        gelu_fn: Callable[[array], array] = nn.gelu,
    ) -> None:
        super().__init__()
        self.num_heads = TEXT_HEADS
        self.head_dim = TEXT_DIM // TEXT_HEADS
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = linear_cls(TEXT_DIM, TEXT_DIM, bias=True)
        self.k = linear_cls(TEXT_DIM, TEXT_DIM, bias=True)
        self.v = linear_cls(TEXT_DIM, TEXT_DIM, bias=True)
        self.attn_out = linear_cls(TEXT_DIM, TEXT_DIM, bias=True)
        self.attn_norm = norm_cls(TEXT_DIM, eps=1e-12)
        self.ffn_in = linear_cls(TEXT_DIM, TEXT_MLP, bias=True)
        self.ffn_out = linear_cls(TEXT_MLP, TEXT_DIM, bias=True)
        self.ffn_norm = norm_cls(TEXT_DIM, eps=1e-12)
        self._gelu = gelu_fn

    def __call__(self, x: array, mask: array) -> array:
        b, t, c = x.shape
        shape = (b, t, self.num_heads, self.head_dim)
        q = _mx.transpose(_mx.reshape(self.q(x), shape), (0, 2, 1, 3))
        k = _mx.transpose(_mx.reshape(self.k(x), shape), (0, 2, 1, 3))
        v = _mx.transpose(_mx.reshape(self.v(x), shape), (0, 2, 1, 3))
        attn = _mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn = self.attn_out(_mx.reshape(_mx.transpose(attn, (0, 2, 1, 3)), (b, t, c)))
        x = self.attn_norm(x + attn)
        h = self.ffn_out(self._gelu(self.ffn_in(x)))
        return self.ffn_norm(x + h)


class TextTower(nn.Module):
    """PubMedBERT-256 encoder with CLS pooling and 2-layer GELU projection to 512-D."""

    def __init__(self, *, precision: Precision = "source-fp32") -> None:
        super().__init__()
        linear_cls, _, norm_cls, gelu_fn = _layer_classes(precision)
        self._mask_dtype = _mx.bfloat16 if precision == "fast-bf16" else _mx.float32
        self.word_embeddings = nn.Embedding(TEXT_VOCAB, TEXT_DIM)
        self.position_embeddings = nn.Embedding(TEXT_MAX_POS, TEXT_DIM)
        self.token_type_embeddings = nn.Embedding(2, TEXT_DIM)
        self.embed_norm = norm_cls(TEXT_DIM, eps=1e-12)
        self.layers = [
            _BertLayer(linear_cls=linear_cls, norm_cls=norm_cls, gelu_fn=gelu_fn)
            for _ in range(TEXT_LAYERS)
        ]
        self.proj0 = nn.Linear(TEXT_DIM, TEXT_PROJ_HIDDEN, bias=False)
        self.proj2 = nn.Linear(TEXT_PROJ_HIDDEN, EMBED_DIM, bias=False)

    def __call__(self, input_ids: array, attention_mask: array) -> array:
        """Encode ``(B, T)`` token IDs with ``(B, T)`` binary attention mask to FP32 512-D."""
        b, t = input_ids.shape
        positions = _mx.arange(t, dtype=_mx.int32)[None, :]
        token_types = _mx.zeros((b, t), dtype=_mx.int32)
        x = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(positions)
            + self.token_type_embeddings(token_types)
        )
        x = self.embed_norm(x)
        # Additive attention mask: 0 for active tokens, -1e9 for padding.
        additive = (1.0 - attention_mask.astype(_mx.float32))[:, None, None, :] * _mx.array(
            -1e9, dtype=_mx.float32
        )
        if self._mask_dtype != _mx.float32:
            additive = additive.astype(self._mask_dtype)
        for layer in self.layers:
            x = layer(x, additive)
        cls = x[:, 0, :]
        return self.proj2(nn.gelu(self.proj0(cls)))


class BiomedCLIP(nn.Module):
    """Dual-encoder BiomedCLIP model for 2D medical image and text embeddings."""

    def __init__(
        self, *, precision: Precision = "source-fp32", compile_graph: bool = True
    ) -> None:
        parsed = parse_precision(precision)
        prepare_runtime(parsed)
        super().__init__()
        self.precision: Precision = parsed
        self._compile_graph = compile_graph
        self.vision = VisionTower(precision=parsed)
        self.text = TextTower(precision=parsed)
        self.logit_scale = _mx.array(0.0, dtype=_mx.float32)
        self._compiled_images: dict[bool, Callable[[array], array]] = {}
        self._compiled_texts: dict[bool, Callable[[array, array], array]] = {}

    def load_weights(
        self, file_or_weights: str | list[tuple[str, array]], strict: bool = True
    ) -> Self:
        """Load weights and invalidate any compiled traces built for prior parameters."""
        loaded = super().load_weights(file_or_weights, strict=strict)
        self._compiled_images.clear()
        self._compiled_texts.clear()
        return loaded

    @staticmethod
    def _make_image_fn(
        owner_ref: weakref.ReferenceType[BiomedCLIP], *, normalize: bool
    ) -> Callable[[array], array]:
        def _forward(images: array) -> array:
            owner = owner_ref()
            if owner is None:
                raise RuntimeError("BiomedCLIP instance was garbage-collected")
            return owner._encode_images_eager(images, normalize=normalize)

        return _mx.compile(_forward)

    @staticmethod
    def _make_text_fn(
        owner_ref: weakref.ReferenceType[BiomedCLIP], *, normalize: bool
    ) -> Callable[[array, array], array]:
        def _forward(input_ids: array, attention_mask: array) -> array:
            owner = owner_ref()
            if owner is None:
                raise RuntimeError("BiomedCLIP instance was garbage-collected")
            return owner._encode_texts_eager(input_ids, attention_mask, normalize=normalize)

        return _mx.compile(_forward)

    def _encode_images_eager(self, images: array, *, normalize: bool) -> array:
        features = self.vision(images)
        if normalize:
            norm = _mx.sqrt(_mx.sum(features * features, axis=-1, keepdims=True))
            features = features / _mx.maximum(norm, _mx.array(1e-12, dtype=_mx.float32))
        return features

    def _encode_texts_eager(
        self, input_ids: array, attention_mask: array, *, normalize: bool
    ) -> array:
        features = self.text(input_ids, attention_mask)
        if normalize:
            norm = _mx.sqrt(_mx.sum(features * features, axis=-1, keepdims=True))
            features = features / _mx.maximum(norm, _mx.array(1e-12, dtype=_mx.float32))
        return features

    def encode_images(self, images: array, *, normalize: bool = True) -> array:
        """Encode normalized ``(B, 224, 224, 3)`` images to FP32 512-D embeddings."""
        if not self._compile_graph:
            return self._encode_images_eager(images, normalize=normalize)
        compiled = self._compiled_images.get(normalize)
        if compiled is None:
            compiled = BiomedCLIP._make_image_fn(weakref.ref(self), normalize=normalize)
            self._compiled_images[normalize] = compiled
        return compiled(images)

    def encode_texts(
        self, input_ids: array, attention_mask: array, *, normalize: bool = True
    ) -> array:
        """Encode tokenized prompts to FP32 512-D embeddings."""
        if not self._compile_graph:
            return self._encode_texts_eager(input_ids, attention_mask, normalize=normalize)
        compiled = self._compiled_texts.get(normalize)
        if compiled is None:
            compiled = BiomedCLIP._make_text_fn(weakref.ref(self), normalize=normalize)
            self._compiled_texts[normalize] = compiled
        return compiled(input_ids, attention_mask)


def _map_safetensors_key(key: str) -> str:
    if key == "logit_scale":
        return "logit_scale"
    if key == "visual.trunk.cls_token":
        return "vision.cls_token"
    if key == "visual.trunk.pos_embed":
        return "vision.pos_embed"
    if key.startswith("visual.trunk.patch_embed.proj."):
        return "vision.patch_proj." + key.removeprefix("visual.trunk.patch_embed.proj.")
    if key.startswith("visual.trunk.norm."):
        return "vision.norm." + key.removeprefix("visual.trunk.norm.")
    if key == "visual.head.proj.weight":
        return "vision.head_proj.weight"
    if key.startswith("visual.trunk.blocks."):
        rest = key.removeprefix("visual.trunk.blocks.")
        idx, _, tail = rest.partition(".")
        tail = tail.removeprefix("mlp.")
        return f"vision.blocks.{idx}.{tail}"
    if key.startswith("text.transformer.embeddings."):
        tail = key.removeprefix("text.transformer.embeddings.")
        if tail.startswith("LayerNorm."):
            return "text.embed_norm." + tail.removeprefix("LayerNorm.")
        return f"text.{tail}"
    if key.startswith("text.transformer.encoder.layer."):
        rest = key.removeprefix("text.transformer.encoder.layer.")
        idx, _, tail = rest.partition(".")
        remap = {
            "attention.self.query.": "q.",
            "attention.self.key.": "k.",
            "attention.self.value.": "v.",
            "attention.output.dense.": "attn_out.",
            "attention.output.LayerNorm.": "attn_norm.",
            "intermediate.dense.": "ffn_in.",
            "output.dense.": "ffn_out.",
            "output.LayerNorm.": "ffn_norm.",
        }
        for prefix, target in remap.items():
            if tail.startswith(prefix):
                return f"text.layers.{idx}.{target}{tail.removeprefix(prefix)}"
    if key == "text.proj.0.weight":
        return "text.proj0.weight"
    if key == "text.proj.2.weight":
        return "text.proj2.weight"
    raise AssetNotReadyError(f"Unexpected BiomedCLIP checkpoint tensor: {key}")


def load_weights(
    weights_file: Path,
    *,
    precision: Precision = "source-fp32",
    compile_graph: bool = True,
) -> BiomedCLIP:
    """Load converted SafeTensors weights into a ``BiomedCLIP`` module at ``precision``."""
    parsed = parse_precision(precision)
    mx = prepare_runtime(parsed)
    if not weights_file.is_file():
        raise AssetNotReadyError(f"BiomedCLIP weights file is missing: {weights_file}")
    loaded = mx.load(str(weights_file))
    if not isinstance(loaded, dict):
        raise AssetNotReadyError(f"Expected a tensor mapping in {weights_file}")
    bf16 = parsed == "fast-bf16"
    mapped: list[tuple[str, array]] = []
    for raw_key, tensor in loaded.items():
        target = _map_safetensors_key(raw_key)
        dtype = mx.bfloat16 if bf16 and _is_bf16_weight(target) else mx.float32
        arr = tensor.astype(dtype)
        if target == "logit_scale" and arr.shape == (1,):
            arr = mx.reshape(arr, ())
        mapped.append((target, arr))
    model = BiomedCLIP(precision=parsed, compile_graph=compile_graph)
    model.load_weights(mapped, strict=True)
    mx.eval(model.parameters())
    return model


def softmax_rows(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    """Row-wise numerically stable float32 softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)
