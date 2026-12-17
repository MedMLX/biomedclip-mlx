"""BiomedCLIP's open_clip image transform: bicubic resize, center crop and CLIP mean/std."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from medmlx_core.errors import InvalidInputError
from numpy.typing import NDArray
from PIL import Image

IMAGE_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
# 16-bit and float images would be clipped to 8 bits by the RGB conversion.
_HIGH_BIT_DEPTH_MODES = ("I", "I;16", "I;16B", "I;16L", "I;16N", "F")


def prepare_image(path: Path) -> NDArray[np.float32]:
    """Load one 2D image as a normalized ``(224, 224, 3)`` float32 array.

    Follows torchvision's ``Resize(224)`` and ``CenterCrop(224)`` on PIL images, as
    open_clip composes them: the long side is truncated to ``int(224 * long / short)``,
    the crop offset is ``round((size - 224) / 2)``, and the image is converted to RGB
    after cropping, so palette and 1-bit images resize with PIL's nearest-neighbor rule
    and alpha images resize premultiplied.
    """
    try:
        with Image.open(path) as raw:
            # Pillow reports RGB/RGBA before silently reducing 16-bit PNG channels.
            if raw.format == "PNG" and any(
                tile.args in ("RGB;16B", "RGBA;16B", "LA;16B") for tile in raw.tile
            ):
                raise InvalidInputError(f"Render this 16-bit PNG as 8-bit first: {path}")
            raw.load()
            image = raw.copy()
    except OSError as error:
        raise InvalidInputError(f"Could not read image {path}: {error}") from error
    if image.mode in _HIGH_BIT_DEPTH_MODES:
        raise InvalidInputError(
            f"{path} is a {image.mode} image; window it to 8-bit grayscale or RGB first"
        )
    width, height = image.size
    if width < 1 or height < 1:
        raise InvalidInputError(f"Image has empty dimensions: {path}")
    short, long = (width, height) if width <= height else (height, width)
    new_long = int(IMAGE_SIZE * long / short)
    size = (IMAGE_SIZE, new_long) if width <= height else (new_long, IMAGE_SIZE)
    resized = image.resize(size, resample=Image.Resampling.BICUBIC)
    left = round((size[0] - IMAGE_SIZE) / 2.0)
    top = round((size[1] - IMAGE_SIZE) / 2.0)
    cropped = resized.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE)).convert("RGB")
    arr = np.asarray(cropped, dtype=np.float32) / np.float32(255.0)
    return (arr - CLIP_MEAN) / CLIP_STD


def prepare_images(paths: Sequence[Path]) -> NDArray[np.float32]:
    """Load and stack one or more 2D images into a float32 ``(N, 224, 224, 3)`` array."""
    if not paths:
        raise InvalidInputError("At least one image path is required")
    return np.stack([prepare_image(path) for path in paths], axis=0)
