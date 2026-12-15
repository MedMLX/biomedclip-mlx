"""Precision tier policies and bounded MLX cache helper for BiomedCLIP."""

from __future__ import annotations

import os

from medmlx_core.precision_tiers import (
    PRECISIONS,
    Precision,
    check_matmul_precision,
    parse_precision,
    request_precision,
)
from medmlx_core.runtime import apply_default_cache_limit, import_mlx
from medmlx_core.typing import MlxRuntime

_CACHE_LIMIT_ENV = "MEDMLX_MLX_CACHE_LIMIT_MB"
_applied_cache_key: tuple[int, str | None] | None = None


def apply_cache_limit(mx: MlxRuntime) -> int | None:
    """Apply medmlx-core's default MLX cache limit once per runtime and override value."""
    global _applied_cache_key
    key = (id(mx), os.environ.get(_CACHE_LIMIT_ENV))
    if key == _applied_cache_key:
        return None
    limit = apply_default_cache_limit(mx)
    _applied_cache_key = key
    return limit


def prepare_runtime(precision: Precision = "source-fp32") -> MlxRuntime:
    """Validate ``precision``, activate TF32 if requested, admit MLX, and bound cache."""
    parsed = parse_precision(precision)
    request_precision(parsed)
    mx = import_mlx()
    check_matmul_precision(parsed, mx)
    apply_cache_limit(mx)
    return mx


__all__ = [
    "PRECISIONS",
    "Precision",
    "apply_cache_limit",
    "check_matmul_precision",
    "parse_precision",
    "prepare_runtime",
    "request_precision",
]
