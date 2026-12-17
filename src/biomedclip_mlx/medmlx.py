"""MedMLX runner, reusable model and declaration for BiomedCLIP."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, TypeIs, cast

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.files import PathLike, input_file, output_targets, publish
from medmlx_core.outputs import Artifact, artifact
from medmlx_core.outputs import RunResult as _RunResult
from medmlx_core.timing import measure_stage
from medmlx_core.weights import model_folder, weights_revision

from biomedclip_mlx.precision import Precision, parse_precision, prepare_runtime
from biomedclip_mlx.preprocess import prepare_images
from biomedclip_mlx.tokenizer import WordPieceTokenizer

WEIGHTS_FILE = "model.safetensors"
VOCAB_FILE = "vocab.txt"
# Images are prepared and encoded in chunks so a cohort's input never sits in memory at once.
IMAGE_CHUNK = 16

MODEL: ModelDeclaration = {
    "id": "biomedclip",
    "label": "BiomedCLIP",
    "task": "feature-extraction",
    "run": "biomedclip_mlx.medmlx:run",
    "validate_arguments": "biomedclip_mlx.medmlx:validate_arguments",
    "cohort": "biomedclip_mlx.medmlx:load_model",
    "peak_memory_gb": 1.26,
    "summary": "Zero-shot 2D medical image classification, embeddings and image-text retrieval.",
    "example_arguments": {
        "image_paths": ["chest_xray.jpg"],
        "texts": ["chest X-ray", "brain MRI", "histopathology slide"],
        "output_dir": "biomedclip_out",
    },
}


class TopPrediction(TypedDict):
    """Top-ranked label prediction for one input image."""

    image: str
    top_text: str
    probability: float
    scores: dict[str, float]


class Details(TypedDict):
    """Run metadata returned in ``RunResult["details"]``."""

    weights_revision: str | None
    backend: Literal["metal"]
    precision: Precision
    embed_dim: int
    image_count: int
    text_count: int
    logit_scale: float
    predictions: NotRequired[list[TopPrediction]]


type RunResult = _RunResult[Details]


def _is_sequence(value: object) -> TypeIs[Sequence[object]]:
    """Return whether ``value`` is a non-string, non-path sequence."""
    return isinstance(value, Sequence) and not isinstance(value, str | bytes | Path)


def _validate_inputs(
    image_path: object,
    image_paths: object,
    texts: object,
) -> tuple[list[str | Path], list[str]]:
    """Validate BiomedCLIP image/text argument shapes and constraints without disk I/O."""
    if image_path is not None and image_paths is not None:
        raise InvalidInputError("Pass either image_path or image_paths, not both")
    raw_images: list[str | Path] = []
    if image_path is not None:
        if not isinstance(image_path, str | Path) or (
            isinstance(image_path, str) and not image_path.strip()
        ):
            raise InvalidInputError("image_path must be a non-empty path")
        raw_images.append(image_path)
    elif image_paths is not None:
        if not _is_sequence(image_paths):
            raise InvalidInputError("image_paths must be a sequence of image paths")
        for item in image_paths:
            if not isinstance(item, str | Path) or (isinstance(item, str) and not item.strip()):
                raise InvalidInputError("Each entry in image_paths must be a non-empty path")
            raw_images.append(item)

    resolved_texts: list[str] = []
    if texts is not None:
        if not _is_sequence(texts):
            raise InvalidInputError("texts must be a sequence of strings")
        for item in texts:
            if not isinstance(item, str) or not item.strip():
                raise InvalidInputError("Each entry in texts must be a non-empty string")
            resolved_texts.append(item)
        if len(set(resolved_texts)) != len(resolved_texts):
            raise InvalidInputError("texts must not repeat a prompt; scores are keyed by prompt")

    if not raw_images and not resolved_texts:
        raise InvalidInputError(
            "Provide at least one image (image_path/image_paths) or text prompt"
        )
    return raw_images, resolved_texts


def validate_arguments(
    *,
    image_path: object = None,
    image_paths: object = None,
    texts: object = None,
    precision: object = "source-fp32",
    **_: object,
) -> None:
    """Validate BiomedCLIP inputs and precision without touching files or MLX."""
    if not isinstance(precision, str):
        raise InvalidInputError("precision must be a string")
    parse_precision(precision)
    _validate_inputs(image_path, image_paths, texts)


def _resolve_inputs(
    image_path: PathLike | None,
    image_paths: Sequence[PathLike] | None,
    texts: Sequence[str] | None,
) -> tuple[list[Path], list[str]]:
    raw_images, resolved_texts = _validate_inputs(image_path, image_paths, texts)
    resolved_images = [input_file("image_paths", item) for item in raw_images]
    return resolved_images, resolved_texts


def _check_folder(folder: Path) -> tuple[Path, Path]:
    weights = folder / WEIGHTS_FILE
    vocab = folder / VOCAB_FILE
    if not weights.is_file():
        raise AssetNotReadyError(f"BiomedCLIP weights file is missing: {weights}")
    if not vocab.is_file():
        raise AssetNotReadyError(f"BiomedCLIP vocabulary file is missing: {vocab}")
    return weights, vocab


class BiomedCLIPModel:
    """Reusable BiomedCLIP dual encoder keeping weights resident on Metal across calls."""

    def __init__(
        self,
        *,
        weights_path: PathLike | None = None,
        precision: Precision = "source-fp32",
    ) -> None:
        parsed = parse_precision(precision)
        if weights_path is None:
            prepare_runtime(parsed)
        self._precision: Precision = parsed
        self._folder = model_folder("biomedclip", weights_path)
        self._revision = weights_revision(self._folder)
        weights_file, vocab_file = _check_folder(self._folder)
        self._mx = prepare_runtime(parsed)
        from biomedclip_mlx.model import load_weights

        with measure_stage("loading"):
            self._tokenizer = WordPieceTokenizer(vocab_file)
            self._model = load_weights(weights_file, precision=parsed)
        self._closed = False

    def run(
        self,
        *,
        output_dir: PathLike,
        image_path: PathLike | None = None,
        image_paths: Sequence[PathLike] | None = None,
        texts: Sequence[str] | None = None,
        overwrite: bool = False,
    ) -> RunResult:
        """Encode images and/or texts and compute zero-shot scores when both are given."""
        if self._closed:
            raise RuntimeError("BiomedCLIP model is closed")
        images, prompts = _resolve_inputs(image_path, image_paths, texts)
        targets = output_targets(
            output_dir,
            {"embeddings": "embeddings.npz", "summary": "summary.json"},
            overwrite=overwrite,
            inputs=images,
        )
        mx = self._mx

        from biomedclip_mlx.model import EMBED_DIM, softmax_rows

        arrays: dict[str, np.ndarray[tuple[int, ...], np.dtype[np.float32]]] = {}
        img_emb_np: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None
        txt_emb_np: np.ndarray[tuple[int, ...], np.dtype[np.float32]] | None = None

        with measure_stage("preprocessing"):
            tok_ids = self._tokenizer.encode(prompts) if prompts else None

        with measure_stage("inference"):
            if images:
                chunks: list[np.ndarray[tuple[int, ...], np.dtype[np.float32]]] = []
                for start in range(0, len(images), IMAGE_CHUNK):
                    batch = prepare_images(images[start : start + IMAGE_CHUNK])
                    img_emb = self._model.encode_images(mx.array(batch))
                    mx.eval(img_emb)
                    chunks.append(np.asarray(img_emb, dtype=np.float32))
                img_emb_np = np.concatenate(chunks, axis=0)
                arrays["image_embeddings"] = img_emb_np
            if tok_ids is not None:
                ids_arr = mx.array(tok_ids, dtype=mx.int32)
                mask_arr = (ids_arr != self._tokenizer.pad_id).astype(mx.int32)
                txt_emb = self._model.encode_texts(ids_arr, mask_arr)
                mx.eval(txt_emb)
                txt_emb_np = np.asarray(txt_emb, dtype=np.float32)
                arrays["text_embeddings"] = txt_emb_np
            scale = float(np.exp(float(cast(float, self._model.logit_scale.item()))))
            arrays["logit_scale"] = np.array(scale, dtype=np.float32)

        predictions: list[TopPrediction] | None = None
        if img_emb_np is not None and txt_emb_np is not None:
            logits = (img_emb_np @ txt_emb_np.T) * np.float32(scale)
            probs = softmax_rows(logits)
            arrays["logits"] = logits.astype(np.float32)
            arrays["probabilities"] = probs
            predictions = []
            for idx, img_p in enumerate(images):
                row = probs[idx]
                best = int(np.argmax(row))
                predictions.append(
                    {
                        "image": img_p.name,
                        "top_text": prompts[best],
                        "probability": float(row[best]),
                        "scores": {text: float(row[j]) for j, text in enumerate(prompts)},
                    }
                )

        summary_payload: dict[str, object] = {
            "weights_revision": self._revision,
            "backend": "metal",
            "precision": self._precision,
            "embed_dim": EMBED_DIM,
            "images": [p.as_posix() for p in images],
            "texts": prompts,
            "logit_scale": scale,
        }
        if predictions is not None:
            summary_payload["predictions"] = predictions

        def _write_npz(path: Path) -> None:
            with path.open("wb") as handle:
                np.savez_compressed(handle, allow_pickle=False, **arrays)

        def _write_json(path: Path) -> None:
            path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

        with measure_stage("writing"):
            publish({targets["embeddings"]: _write_npz, targets["summary"]: _write_json})

        artifacts: dict[str, Artifact] = {
            "embeddings": artifact(kind="feature_tensor", coordinate_space="not_applicable"),
            "summary": artifact(kind="report", coordinate_space="not_applicable"),
        }
        details: Details = {
            "weights_revision": self._revision,
            "backend": "metal",
            "precision": self._precision,
            "embed_dim": EMBED_DIM,
            "image_count": len(images),
            "text_count": len(prompts),
            "logit_scale": scale,
        }
        if predictions is not None:
            details["predictions"] = predictions
        return {
            "outputs": {role: path.as_posix() for role, path in targets.items()},
            "artifacts": artifacts,
            "details": details,
        }

    def close(self) -> None:
        """Release model weights and clear the MLX cache."""
        if not self._closed:
            del self._model
            self._mx.clear_cache()
            self._closed = True

    def __enter__(self) -> BiomedCLIPModel:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def load_model(
    *, weights_path: PathLike | None = None, precision: Precision = "source-fp32"
) -> BiomedCLIPModel:
    """Load BiomedCLIP once for a batch of zero-shot classification or retrieval calls."""
    return BiomedCLIPModel(weights_path=weights_path, precision=precision)


def run(
    *,
    output_dir: PathLike,
    image_path: PathLike | None = None,
    image_paths: Sequence[PathLike] | None = None,
    texts: Sequence[str] | None = None,
    weights_path: PathLike | None = None,
    precision: Precision = "source-fp32",
    overwrite: bool = False,
) -> RunResult:
    """Encode 2D medical images and/or clinical text prompts with BiomedCLIP on Metal."""
    parsed = parse_precision(precision)
    _resolve_inputs(image_path, image_paths, texts)
    with load_model(weights_path=weights_path, precision=parsed) as model:
        return model.run(
            output_dir=output_dir,
            image_path=image_path,
            image_paths=image_paths,
            texts=texts,
            overwrite=overwrite,
        )
