"""
Shared utilities for Intel NPU Acceleration Library.

Centralizes common helpers to eliminate duplication across modules.
"""

__all__ = ["clean_name", "get_package_version", "is_torch_compiling"]

import re
from typing import Any

import torch

_TORCH_IS_COMPILING: Any = getattr(getattr(torch, "compiler", None), "is_compiling", None)
_TORCH_JIT_IS_TRACING: Any = getattr(getattr(torch, "jit", None), "is_tracing", None)


def get_package_version(default: str = "0.2.0") -> str:
    """Return the installed ``intel_npu_acceleration`` distribution version."""
    try:
        from importlib.metadata import version as _dist_version

        return _dist_version("intel_npu_acceleration")
    except Exception:
        return default


def is_torch_compiling() -> bool:
    """Return True while TorchDynamo/FX or legacy TorchScript JIT is tracing/compiling."""
    if _TORCH_IS_COMPILING is not None:
        try:
            if _TORCH_IS_COMPILING():
                return True
        except Exception:
            pass
    if _TORCH_JIT_IS_TRACING is not None:
        try:
            if _TORCH_JIT_IS_TRACING():
                return True
        except Exception:
            pass
    return False


def clean_name(name: str, strip_leading: bool = True) -> str:
    """Normalize operator/placeholder names for robust matching.

    Strips trailing numeric/symbol suffixes and lowercases for
    case-insensitive comparison. FX-tracer artifacts (leading ``L__``)
    are stripped only when ``strip_leading`` is True — Dynamo/JIT graphs
    use ``l_``-prefixed placeholder names where the prefix is significant.

    Example:
        'L__args_0_' -> 'args'
        'l_x_0' with strip_leading=False -> 'l_x'
    """
    if strip_leading:
        name = re.sub(r"^[lL]__?", "", name)
    return re.sub(r"[\d._]+$", "", name).lower()
