"""Tensor factory, Tensor.to/npu, and nn.Module.to/npu patches for Intel NPU."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch
import torch.nn as nn

from .accelerator_bridge import _get_device_module, _has_explicit_device, _is_npu_device

logger = logging.getLogger("intel_npu_acceleration.backends.npu")

# ---------------------------------------------------------------------------
# Factory patches: torch.*(device="npu") → CPU zero-copy with is_npu flag
# ---------------------------------------------------------------------------

def _patch_tensor_factories() -> None:
    factories = [
        "empty", "zeros", "ones", "randn", "rand", "randint",
        "arange", "eye", "full", "empty_like", "zeros_like",
        "ones_like", "randn_like", "as_tensor", "tensor",
    ]
    for name in factories:
        if hasattr(torch, name) and not hasattr(getattr(torch, name), "_npu_patched"):
            orig_fn = getattr(torch, name)

            def _make_wrapper(fn):
                # Preserve the original __name__/__qualname__ so introspection,
                # dynamo graph names, and the OpRegistry canonical matching all
                # see e.g. "arange" instead of "wrapper".
                @functools.wraps(fn)
                def wrapper(*args, **kwargs):
                    dev = kwargs.get("device", None)
                    is_npu = False
                    if dev is not None and _is_npu_device(dev):
                        is_npu = True
                        kwargs["device"] = torch.device("cpu")
                    res = fn(*args, **kwargs)
                    if is_npu and isinstance(res, torch.Tensor):
                        try:
                            res._is_npu = True
                        except Exception:
                            pass
                    return res
                wrapper._npu_patched = True  # type: ignore[attr-defined]
                return wrapper

            setattr(torch, name, _make_wrapper(orig_fn))

# ---------------------------------------------------------------------------
# torch.Tensor patches: .to("npu"), .npu(), .is_npu
# ---------------------------------------------------------------------------

_original_tensor_to = torch.Tensor.to

def _tensor_to_npu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    target_is_npu = False
    new_args = list(args)
    new_kwargs = dict(kwargs)

    has_dev, dev = _has_explicit_device(args, kwargs)
    if has_dev and _is_npu_device(dev):
        target_is_npu = True
        if args and isinstance(args[0], (str, torch.device)):
            new_args[0] = torch.device("cpu")
        elif "device" in new_kwargs:
            new_kwargs["device"] = torch.device("cpu")

    res = _original_tensor_to(self, *new_args, **new_kwargs)
    if target_is_npu:
        if res is self and not (torch.is_grad_enabled() and res.requires_grad):
            res = res.view_as(res)
        try:
            res._is_npu = True
        except Exception:
            pass
    elif has_dev:
        if (
            res is self
            and getattr(self, "_is_npu", False)
            and not (torch.is_grad_enabled() and res.requires_grad)
        ):
            res = res.view_as(res)
        try:
            res._is_npu = False
        except Exception:
            pass
    else:
        # Preserve is_npu flag across dtype/memory format changes
        if getattr(self, "_is_npu", False):
            try:
                res._is_npu = True
            except Exception:
                pass
    return res


def _tensor_npu(self: torch.Tensor, device: Any = None, non_blocking: bool = False, copy: bool = False) -> torch.Tensor:
    dev_str = f"npu:{device}" if device is not None and isinstance(device, int) else "npu"
    return self.to(dev_str, non_blocking=non_blocking, copy=copy)


@property
def _is_npu_property(self: torch.Tensor) -> bool:
    return bool(getattr(self, "_is_npu", False) or (self.device.type in ("npu", "privateuseone")))

# ---------------------------------------------------------------------------
# nn.Module.to("npu") & nn.Module.npu() → torch.compile(backend="npu")
# ---------------------------------------------------------------------------

_original_module_to = nn.Module.to

def _module_to_npu(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
    target_device = None
    has_dev, dev = _has_explicit_device(args, kwargs)
    if has_dev and _is_npu_device(dev):
        target_device = torch.device(dev) if not isinstance(dev, torch.device) else dev

    if target_device is not None:
        device_mod = _get_device_module()
        if device_mod.is_available():
            req_dtype = next((a for a in args if isinstance(a, torch.dtype)), kwargs.get("dtype"))
            compiled_dtype = getattr(self, "_npu_compiled_dtype", None)
            if getattr(self, "_is_npu_compiled", False) and (req_dtype is None or req_dtype == compiled_dtype):
                return self
            try:
                base_mod = _original_module_to(self, dtype=req_dtype) if req_dtype is not None else self
                compiled = torch.compile(base_mod, backend="npu")
                compiled._is_npu_compiled = True  # type: ignore[attr-defined]
                compiled._npu_device = target_device  # type: ignore[attr-defined]
                compiled._npu_compiled_dtype = req_dtype  # type: ignore[attr-defined]
                return compiled
            except Exception as e:
                logger.warning(f"torch.compile(npu) failed: {e}")
                return self
        else:
            logger.warning("NPU not available, model.to('npu') falling back to CPU")
            cpu_args = [torch.device("cpu") if _is_npu_device(a) else a for a in args]
            cpu_kwargs = {k: (torch.device("cpu") if _is_npu_device(v) else v) for k, v in kwargs.items()}
            return _original_module_to(self, *cpu_args, **cpu_kwargs)
    return _original_module_to(self, *args, **kwargs)


def _module_npu(self: nn.Module, device: Any = None) -> nn.Module:
    dev_str = f"npu:{device}" if device is not None and isinstance(device, int) else "npu"
    return self.to(dev_str)

# ---------------------------------------------------------------------------
# Patch installer
# ---------------------------------------------------------------------------

def _setup_patches() -> None:
    _module_to_npu.__name__ = "to"
    _module_to_npu.__qualname__ = "Module.to"
    _module_npu.__name__ = "npu"
    _module_npu.__qualname__ = "Module.npu"

    _tensor_to_npu.__name__ = "to"
    _tensor_to_npu.__qualname__ = "Tensor.to"
    _tensor_npu.__name__ = "npu"
    _tensor_npu.__qualname__ = "Tensor.npu"

    if not hasattr(nn.Module, "_npu_patched"):
        nn.Module.to = _module_to_npu  # type: ignore[attr-defined]
        nn.Module.npu = _module_npu  # type: ignore[attr-defined]
        nn.Module._npu_patched = True  # type: ignore[attr-defined]

    if not hasattr(torch.Tensor, "_npu_patched"):
        torch.Tensor.to = _tensor_to_npu  # type: ignore[attr-defined]
        torch.Tensor.npu = _tensor_npu  # type: ignore[attr-defined]
        torch.Tensor.is_npu = _is_npu_property  # type: ignore[attr-defined]
        torch.Tensor._tensor_to_npu = _tensor_to_npu  # type: ignore[attr-defined]
        torch.Tensor._npu_patched = True  # type: ignore[attr-defined]

    try:
        _patch_tensor_factories()
    except Exception as e:
        logger.debug(f"factory patch failed: {e}")

