"""Tokenizer and image-preparation parity with open_clip, and runner input validation."""

from __future__ import annotations

import json
import subprocess
import sys
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.runtime import import_mlx
from mlx.utils import tree_flatten
from PIL import Image

from biomedclip_mlx.medmlx import run
from biomedclip_mlx.model import BiomedCLIP, load_weights
from biomedclip_mlx.precision import Precision, apply_cache_limit, parse_precision
from biomedclip_mlx.preprocess import prepare_image
from biomedclip_mlx.tokenizer import CONTEXT_LENGTH, WordPieceTokenizer

if TYPE_CHECKING:
    from mlx.core import array

_VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "a",
    "patient",
    "'",
    "s",
    '"',
    "lesion",
    "<",
    "5",
    "mm",
    "&",
    "stable",
    "mass",
    "noted",
    "cafe",
    "-",
    "au",
    "lait",
    "fibrosis",
    "?",
    "pleural",
    "effusion",
    "ct",
    "scan",
    "##s",
    "x",
    "ray",
]

# Expected ids come from open_clip's HFTokenizer cleaning (ftfy, HTML unescape, whitespace)
# followed by transformers' BertTokenizerFast(do_lower_case=True) on the same vocabulary.
_GOLDEN = [
    (
        "A patient\u2019s \u201clesion\u201d &lt;5 mm &amp; stable",
        [2, 5, 6, 7, 8, 9, 10, 9, 11, 12, 13, 14, 15, 3],
    ),
    ("mass\x0cnoted", [2, 16, 17, 3]),
    ("Caf\u00e9-au-lait \ufb01brosis?", [2, 18, 19, 20, 19, 21, 22, 23, 3]),
    ("pleural effusion [SEP] ct", [2, 24, 25, 3, 26, 3]),
    ("\uff23\uff34 scans\ue000", [2, 26, 27, 28, 3]),
    ("x-ray " * 200, [2, *([29, 19, 30] * 84), 29, 19, 3]),
]


@pytest.mark.parametrize(("text", "expected"), _GOLDEN)
def test_tokenizer_matches_open_clip_hf_tokenizer(
    tmp_path: Path, text: str, expected: list[int]
) -> None:
    """Match open_clip's cleaning, BERT normalization, special tokens and truncation."""
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(_VOCAB) + "\n", encoding="utf-8")
    ids = WordPieceTokenizer(vocab).encode_one(text)
    assert len(ids) == CONTEXT_LENGTH
    assert ids == expected + [0] * (CONTEXT_LENGTH - len(expected))


# Pixels sampled from open_clip's BiomedCLIP transform at (row, col) on gradient images. A
# 400x300 image exercises the truncated long side (298, not 299); a 227x224 image exercises
# the round-half-even crop offset (2, not 1).
_SAMPLES = ((0, 0), (0, 223), (223, 0), (112, 112), (223, 223))
_GOLDEN_PIXELS = {
    (400, 300): [
        [-1.339711, -1.752097, -0.769216],
        [1.463187, -1.752097, -0.157754],
        [-1.339711, 2.074884, -0.157754],
        [0.061738, 0.153889, -0.143534],
        [1.463187, 2.074884, 0.453709],
    ],
    (227, 224): [
        [-1.763066, -1.752097, -1.45178],
        [1.901139, -1.752097, 1.719295],
        [-1.763066, 2.074884, 1.719295],
        [0.076336, 0.168897, 1.733515],
        [1.901139, 2.074884, 1.250033],
    ],
}


@pytest.mark.parametrize("size", list(_GOLDEN_PIXELS))
def test_prepare_image_matches_open_clip_transform(tmp_path: Path, size: tuple[int, int]) -> None:
    """Resize, crop and normalize non-square images exactly as torchvision does."""
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width]
    pixels = np.stack(
        [xx * 255 // (width - 1), yy * 255 // (height - 1), (xx + yy) % 256], axis=-1
    ).astype(np.uint8)
    path = tmp_path / "gradient.png"
    Image.fromarray(pixels).save(path)
    out = prepare_image(path)
    assert out.shape == (224, 224, 3)
    observed = [out[row, col] for row, col in _SAMPLES]
    np.testing.assert_allclose(observed, _GOLDEN_PIXELS[size], atol=1e-5)


def test_rejects_16_bit_color_png(tmp_path: Path) -> None:
    """Pillow exposes this single-pixel RGB16 PNG as an ordinary RGB image."""
    path = tmp_path / "color.png"
    path.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000011002000000c0e78f9d000000"
        "0f49444154789c63103209ab98b507000627026b0eded57a0000000049454e44ae426082"
    ))
    with pytest.raises(InvalidInputError, match="8-bit"):
        prepare_image(path)


def test_prepare_image_rejects_16_bit_images(tmp_path: Path) -> None:
    """Refuse images the RGB conversion would clip to 8 bits."""
    path = tmp_path / "xray16.png"
    Image.fromarray(np.full((64, 64), 4000, dtype=np.uint16)).save(path)
    with pytest.raises(InvalidInputError, match="8-bit"):
        prepare_image(path)


def test_runner_rejects_invalid_inputs_before_loading_weights(tmp_path: Path) -> None:
    """Validate arguments before touching weights or MLX."""
    with pytest.raises(InvalidInputError):
        run(output_dir=tmp_path / "out", weights_path=tmp_path / "missing")
    img = tmp_path / "a.png"
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(img)
    with pytest.raises(InvalidInputError):
        run(image_path=img, image_paths=[img], output_dir=tmp_path / "out", weights_path=tmp_path)
    with pytest.raises(InvalidInputError, match="repeat"):
        run(image_path=img, texts=["mass", "mass"], output_dir=tmp_path / "out")
    with pytest.raises(AssetNotReadyError):
        run(image_path=img, output_dir=tmp_path / "out", weights_path=tmp_path)
    with pytest.raises(InvalidInputError, match="precision"):
        run(
            image_path=img,
            output_dir=tmp_path / "out",
            weights_path=tmp_path,
            precision=cast(Precision, "fp16"),
        )


def _to_upstream_key(name: str) -> str:
    if name == "logit_scale":
        return "logit_scale"
    if name == "vision.cls_token":
        return "visual.trunk.cls_token"
    if name == "vision.pos_embed":
        return "visual.trunk.pos_embed"
    if name.startswith("vision.patch_proj."):
        return "visual.trunk.patch_embed.proj." + name.removeprefix("vision.patch_proj.")
    if name.startswith("vision.norm."):
        return "visual.trunk.norm." + name.removeprefix("vision.norm.")
    if name == "vision.head_proj.weight":
        return "visual.head.proj.weight"
    if name.startswith("vision.blocks."):
        rest = name.removeprefix("vision.blocks.")
        idx, _, tail = rest.partition(".")
        if tail.startswith(("fc1.", "fc2.")):
            return f"visual.trunk.blocks.{idx}.mlp.{tail}"
        return f"visual.trunk.blocks.{idx}.{tail}"
    if name.startswith("text.embed_norm."):
        return "text.transformer.embeddings.LayerNorm." + name.removeprefix("text.embed_norm.")
    if name.startswith(
        ("text.word_embeddings.", "text.position_embeddings.", "text.token_type_embeddings.")
    ):
        return "text.transformer.embeddings." + name.removeprefix("text.")
    if name.startswith("text.layers."):
        rest = name.removeprefix("text.layers.")
        idx, _, tail = rest.partition(".")
        remap = {
            "q.": "attention.self.query.",
            "k.": "attention.self.key.",
            "v.": "attention.self.value.",
            "attn_out.": "attention.output.dense.",
            "attn_norm.": "attention.output.LayerNorm.",
            "ffn_in.": "intermediate.dense.",
            "ffn_out.": "output.dense.",
            "ffn_norm.": "output.LayerNorm.",
        }
        for prefix, target in remap.items():
            if tail.startswith(prefix):
                return f"text.transformer.encoder.layer.{idx}.{target}{tail.removeprefix(prefix)}"
    if name == "text.proj0.weight":
        return "text.proj.0.weight"
    if name == "text.proj2.weight":
        return "text.proj.2.weight"
    raise AssertionError(f"Unhandled parameter name: {name}")


@pytest.fixture(scope="module")
def seeded_weights_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one deterministic SafeTensors + vocab folder for Metal precision/compile checks."""
    mx = import_mlx()
    folder = tmp_path_factory.mktemp("biomedclip_weights")
    (folder / "vocab.txt").write_text("\n".join(_VOCAB) + "\n", encoding="utf-8")
    template = BiomedCLIP(precision="source-fp32", compile_graph=False)
    flat = tree_flatten(template.parameters())
    payload: dict[str, array] = {}
    for idx, (name, tensor) in enumerate(flat):
        upstream = _to_upstream_key(name)
        if name == "logit_scale":
            arr = mx.array(np.log(10.0), dtype=mx.float32)
        elif name.endswith(".weight") and tensor.ndim == 1:
            arr = mx.ones(tensor.shape, dtype=mx.float32)
        elif name.endswith(".bias"):
            arr = mx.zeros(tensor.shape, dtype=mx.float32)
        else:
            arr = mx.random.normal(tensor.shape, dtype=mx.float32, key=mx.random.key(idx)) * 0.02
        payload[upstream] = arr
    mx.eval(payload)
    mx.save_safetensors(str(folder / "model.safetensors"), payload)
    del template, flat, payload
    mx.clear_cache()
    return folder


def test_precision_validation_and_cache_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate precision tier parsing and bounded MLX cache limit controls."""
    assert parse_precision("source-fp32") == "source-fp32"
    assert parse_precision("tf32") == "tf32"
    assert parse_precision("fast-bf16") == "fast-bf16"
    for invalid in ("fp32", "fp16", "bf16", "", None, 1):
        with pytest.raises(InvalidInputError, match="precision must be"):
            parse_precision(invalid)

    mx = import_mlx()
    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", "256")
    assert apply_cache_limit(mx) == 256 * (1 << 20)
    assert mx.set_cache_limit(256 * (1 << 20)) == 256 * (1 << 20)

    monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", "unlimited")
    assert apply_cache_limit(mx) is None

    for bad in ("bogus", "²"):
        monkeypatch.setenv("MEDMLX_MLX_CACHE_LIMIT_MB", bad)
        with pytest.raises(InvalidInputError, match="MEDMLX_MLX_CACHE_LIMIT_MB"):
            apply_cache_limit(mx)

    monkeypatch.delenv("MEDMLX_MLX_CACHE_LIMIT_MB", raising=False)
    default_limit = apply_cache_limit(mx)
    assert default_limit in {512 * (1 << 20), 1 << 30, 2 << 30}


def test_source_fp32_compiled_matches_eager_and_releases_without_gc(
    seeded_weights_dir: Path,
) -> None:
    """Compiled source-fp32 matches eager inference and forms no self-reference cycle."""
    mx = import_mlx()
    weights = seeded_weights_dir / "model.safetensors"
    eager = load_weights(weights, precision="source-fp32", compile_graph=False)
    compiled = load_weights(weights, precision="source-fp32", compile_graph=True)

    images = mx.random.normal((2, 224, 224, 3), dtype=mx.float32, key=mx.random.key(101))
    ids = mx.array([[2, 24, 25, 3, 0, 0], [2, 26, 27, 3, 0, 0]], dtype=mx.int32)
    mask = (ids != 0).astype(mx.int32)

    eager_img = eager.encode_images(images)
    comp_img = compiled.encode_images(images)
    eager_txt = eager.encode_texts(ids, mask)
    comp_txt = compiled.encode_texts(ids, mask)
    mx.eval(eager_img, comp_img, eager_txt, comp_txt)

    assert comp_img.dtype == mx.float32
    assert comp_txt.dtype == mx.float32
    np.testing.assert_allclose(
        np.asarray(comp_img, dtype=np.float32),
        np.asarray(eager_img, dtype=np.float32),
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(comp_txt, dtype=np.float32),
        np.asarray(eager_txt, dtype=np.float32),
        rtol=0.0,
        atol=1e-5,
    )

    ref = weakref.ref(compiled)
    del compiled, eager, eager_img, comp_img, eager_txt, comp_txt
    assert ref() is None
    mx.clear_cache()


def test_fast_bf16_keeps_norms_heads_and_outputs_fp32_with_high_cosine(
    seeded_weights_dir: Path, tmp_path: Path
) -> None:
    """fast-bf16 casts backbone projections to BF16, keeps norms/heads FP32, and cuts weight RAM."""
    mx = import_mlx()
    weights = seeded_weights_dir / "model.safetensors"
    fp32 = load_weights(weights, precision="source-fp32", compile_graph=True)
    bf16 = load_weights(weights, precision="fast-bf16", compile_graph=True)

    assert bf16.vision.patch_proj.weight.dtype == mx.bfloat16
    assert bf16.vision.blocks[0].attn.qkv.weight.dtype == mx.bfloat16
    assert bf16.text.layers[0].q.weight.dtype == mx.bfloat16
    assert bf16.vision.norm.weight.dtype == mx.float32
    assert bf16.vision.head_proj.weight.dtype == mx.float32
    assert bf16.text.word_embeddings.weight.dtype == mx.float32
    assert bf16.text.embed_norm.weight.dtype == mx.float32
    assert bf16.text.proj0.weight.dtype == mx.float32
    assert bf16.text.proj2.weight.dtype == mx.float32
    assert bf16.logit_scale.dtype == mx.float32

    fp32_bytes = sum(t.nbytes for _, t in tree_flatten(fp32.parameters()))
    bf16_bytes = sum(t.nbytes for _, t in tree_flatten(bf16.parameters()))
    assert bf16_bytes < fp32_bytes * 0.65

    images = mx.random.normal((2, 224, 224, 3), dtype=mx.float32, key=mx.random.key(202))
    ids = mx.array([[2, 24, 25, 3, 0, 0], [2, 26, 27, 3, 0, 0]], dtype=mx.int32)
    mask = (ids != 0).astype(mx.int32)

    ref_img = fp32.encode_images(images)
    act_img = bf16.encode_images(images)
    ref_txt = fp32.encode_texts(ids, mask)
    act_txt = bf16.encode_texts(ids, mask)
    mx.eval(ref_img, act_img, ref_txt, act_txt)

    assert act_img.dtype == mx.float32
    assert act_txt.dtype == mx.float32
    ref_img_np = np.asarray(ref_img, dtype=np.float32)
    act_img_np = np.asarray(act_img, dtype=np.float32)
    ref_txt_np = np.asarray(ref_txt, dtype=np.float32)
    act_txt_np = np.asarray(act_txt, dtype=np.float32)
    assert np.isfinite(act_img_np).all()
    assert np.isfinite(act_txt_np).all()
    assert float(np.min(np.sum(ref_img_np * act_img_np, axis=-1))) > 0.999
    assert float(np.min(np.sum(ref_txt_np * act_txt_np, axis=-1))) > 0.999

    del fp32, bf16, ref_img, act_img, ref_txt, act_txt
    mx.clear_cache()

    img_path = tmp_path / "scan.png"
    Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(img_path)
    out = run(
        image_path=img_path,
        texts=["pleural effusion", "ct scan"],
        weights_path=seeded_weights_dir,
        output_dir=tmp_path / "run_bf16",
        precision="fast-bf16",
    )
    assert out["details"]["precision"] == "fast-bf16"
    summary = json.loads(Path(out["outputs"]["summary"]).read_text(encoding="utf-8"))
    assert summary["precision"] == "fast-bf16"


def test_tf32_precision_runs_in_isolated_process(seeded_weights_dir: Path) -> None:
    """precision='tf32' activates before the first FP32 matmul when launched fresh."""
    probe = (
        "from pathlib import Path\n"
        "from medmlx_core.runtime import tf32_active\n"
        "from medmlx_core.errors import InvalidInputError\n"
        "from biomedclip_mlx.model import load_weights\n"
        f"weights = Path({str(seeded_weights_dir / 'model.safetensors')!r})\n"
        "try:\n"
        "    model = load_weights(weights, precision='tf32', compile_graph=True)\n"
        "except InvalidInputError:\n"
        "    assert not tf32_active()\n"
        "else:\n"
        "    assert model.precision == 'tf32'\n"
        "    assert tf32_active()\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
