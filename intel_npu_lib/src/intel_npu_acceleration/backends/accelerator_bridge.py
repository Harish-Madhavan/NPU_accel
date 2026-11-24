"""PrivateUse1 registration and torch.accelerator bridge for Intel NPU."""

from __future__ import annotations

import functools
import logging
import sys
import time
import types
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger("intel_npu_acceleration.backends.npu")

# ---------------------------------------------------------------------------
# Lazy imports & Device Matching
# ---------------------------------------------------------------------------

def _get_device_module():
    if "intel_npu_acceleration.device" in sys.modules:
        return sys.modules["intel_npu_acceleration.device"]
    from intel_npu_acceleration import device as _device
    return _device


def _is_npu_device(dev: Any) -> bool:
    """Check if a device specification refers to the Intel NPU."""
    if dev is None:
        return False
    if isinstance(dev, str):
        d = dev.strip().lower()
        return d == "npu" or d.startswith("npu:") or "privateuse" in d
    if isinstance(dev, torch.device):
        return dev.type in ("npu", "privateuseone")
    return False


def _has_explicit_device(args: tuple, kwargs: dict) -> tuple[bool, Any]:
    """Check if device argument is explicitly passed in args or kwargs."""
    if args and isinstance(args[0], (str, torch.device)):
        return True, args[0]
    if "device" in kwargs and kwargs["device"] is not None:
        return True, kwargs["device"]
    return False, None


def _safe_device(spec: Any, fallback: str = "cpu") -> torch.device:
    """Build ``torch.device(spec)``, falling back when the spec is unparseable."""
    try:
        return torch.device(spec)
    except Exception:
        return torch.device(fallback)


from intel_npu_acceleration.utils import (
    get_package_version as _package_version,
)
from intel_npu_acceleration.utils import (
    is_torch_compiling as _tracing,
)


def _fallback_to_zero_on_npu_error(orig_fn):
    """Wrap a zero-arg accelerator query: NPU-related RuntimeErrors become 0."""

    def _patched():
        try:
            return orig_fn()
        except (RuntimeError, ModuleNotFoundError) as e:
            if "npu" in str(e).lower():
                return 0
            raise

    return _patched


def _make_acc_forwarder(npu_attr: str, default: Any):
    """Forward a ``torch.accelerator`` query to ``torch.npu`` with a default.

    ``default`` may be a value or a zero-arg factory (e.g. ``dict``) so each
    call gets a fresh mutable object.
    """

    def _forward(device=None):
        if hasattr(torch, "npu"):
            return getattr(torch.npu, npu_attr)(device)
        return default() if callable(default) else default

    return _forward


# torch.accelerator memory/capability queries mirrored from torch.npu,
# with the CPU-fallback default used when torch.npu is absent.
_ACC_FORWARDED_ATTRS: dict[str, Any] = {
    "get_memory_info": lambda dev=None: (16 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024),
    "memory_allocated": 0,
    "max_memory_allocated": 0,
    "memory_reserved": 0,
    "max_memory_reserved": 0,
    "memory_stats": dict,
    "reset_peak_memory_stats": None,
    "get_device_capability": (1, 0),
}

# ---------------------------------------------------------------------------
# Device Properties & Contexts
# ---------------------------------------------------------------------------

class _NPUProperties:
    """Device properties container for Intel NPU, providing both attribute and dict access."""

    def __init__(self, props_dict: dict[str, Any]):
        self.__dict__.update(props_dict)
        self.name: str = str(props_dict.get("name", "Intel(R) AI Boost"))
        self.device_id: int = int(props_dict.get("device_id", 0))
        self.total_memory: int = int(props_dict.get("total_memory", 16 * 1024 * 1024 * 1024))
        self.major: int = 1
        self.minor: int = 0
        self.multi_processor_count: int = int(props_dict.get("optimal_infer_requests", 1))
        self.is_available: bool = bool(props_dict.get("is_available", True))

    def __getitem__(self, key: str) -> Any:
        return self.__dict__[key]

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def get(self, key: str, default: Any = None) -> Any:
        return self.__dict__.get(key, default)

    def __repr__(self) -> str:
        return (
            f"_DeviceProperties(name='{self.name}', major={self.major}, minor={self.minor}, "
            f"total_memory={self.total_memory}B, multi_processor_count={self.multi_processor_count})"
        )

# ---------------------------------------------------------------------------
# Device registration & torch.accelerator bridge
# ---------------------------------------------------------------------------

def _register_privateuse1_backend() -> bool:
    try:
        if hasattr(torch.utils, "rename_privateuse1_backend"):
            torch.utils.rename_privateuse1_backend("npu")
            try:
                if hasattr(torch.utils, "generate_methods_for_privateuse1_backend"):
                    torch.utils.generate_methods_for_privateuse1_backend()
            except Exception as e:
                logger.debug(f"generate_methods failed: {e}")
            try:
                if hasattr(torch, "_register_device_module") and hasattr(torch, "npu"):
                    torch._register_device_module("npu", torch.npu)  # type: ignore[attr-defined]
            except Exception as e:
                logger.debug(f"_register_device_module failed: {e}")

            # Patch torch.accelerator to handle npu seamlessly without C++ kernels
            try:
                import torch.accelerator as _acc

                _orig_cs = getattr(_acc, "current_stream", None)
                if _orig_cs:
                    def _patched_cs(device=None):
                        # During graph capture, return stock behavior: live
                        # Stream objects cannot be reconstructed by Dynamo.
                        if _tracing():
                            return _orig_cs(device)
                        try:
                            if device is not None and _is_npu_device(device):
                                return torch.npu.current_stream(device)  # type: ignore[attr-defined]
                        except Exception:
                            pass
                        try:
                            return _orig_cs(device)
                        except RuntimeError as e:
                            if "npu" in str(e).lower():
                                return torch.npu.current_stream()  # type: ignore[attr-defined]
                            raise
                    _acc.current_stream = _patched_cs  # type: ignore[attr-defined]

                _orig_cdi = getattr(_acc, "current_device_index", None)
                if _orig_cdi:
                    _acc.current_device_index = _fallback_to_zero_on_npu_error(_orig_cdi)  # type: ignore[attr-defined]

                _orig_cd_idx = getattr(_acc, "current_device_idx", None)
                if _orig_cd_idx:
                    _acc.current_device_idx = lambda: _acc.current_device_index()  # type: ignore[attr-defined]

                _orig_sdi = getattr(_acc, "set_device_index", None)
                _orig_sd_idx = getattr(_acc, "set_device_idx", None)
                if _orig_sdi or _orig_sd_idx:
                    def _patched_sdi(device_index):
                        try:
                            if hasattr(torch, "npu"):
                                return torch.npu.set_device(device_index)
                        except Exception:
                            pass
                    if _orig_sdi:
                        _acc.set_device_index = _patched_sdi  # type: ignore[attr-defined]
                    if _orig_sd_idx:
                        _acc.set_device_idx = _patched_sdi  # type: ignore[attr-defined]

                class _PatchedDeviceIndex:
                    def __init__(self, device: int | None = None, /) -> None:
                        self.idx = device
                        self.prev_idx = -1

                    def __enter__(self) -> None:
                        if self.idx is not None and hasattr(torch, "npu"):
                            self.prev_idx = torch.npu.current_device()
                            torch.npu.set_device(self.idx)

                    def __exit__(self, *exc_info: object) -> None:
                        if self.idx is not None and self.prev_idx != -1 and hasattr(torch, "npu"):
                            torch.npu.set_device(self.prev_idx)

                _acc.device_index = _PatchedDeviceIndex  # type: ignore[attr-defined]

                _orig_sync = getattr(_acc, "synchronize", None)
                if _orig_sync:
                    def _patched_sync(device=None):
                        try:
                            if device is None or _is_npu_device(device):
                                return torch.npu.synchronize(device)
                        except Exception:
                            pass
                        try:
                            return _orig_sync(device)
                        except RuntimeError as e:
                            if "npu" in str(e).lower():
                                return torch.npu.synchronize()
                            raise
                    _acc.synchronize = _patched_sync  # type: ignore[attr-defined]

                _orig_ec = getattr(_acc, "empty_cache", None)
                if _orig_ec:
                    def _patched_ec():
                        try:
                            return torch.npu.empty_cache()
                        except Exception:
                            pass
                        try:
                            return _orig_ec()
                        except Exception:
                            pass
                    _acc.empty_cache = _patched_ec  # type: ignore[attr-defined]

                _orig_dc = getattr(_acc, "device_count", None)
                if _orig_dc:
                    def _patched_dc():
                        try:
                            if hasattr(torch, "npu"):
                                return torch.npu.device_count()
                        except Exception:
                            pass
                        return 1
                    _acc.device_count = _patched_dc  # type: ignore[attr-defined]

                _orig_ia = getattr(_acc, "is_available", None)
                if _orig_ia:
                    def _patched_ia():
                        # During graph capture, report unavailable: Dynamo
                        # cannot represent NPU stream state (torch has no C++
                        # device integration for npu), so proceeding as if an
                        # accelerator exists crashes SymbolicStreamState for
                        # EVERY torch.compile on the machine. CPU-only torch
                        # behaves identically. Runtime answers are unchanged.
                        if _tracing():
                            return False
                        try:
                            if hasattr(torch, "npu"):
                                return torch.npu.is_available()
                        except Exception:
                            pass
                        return True
                    _acc.is_available = _patched_ia  # type: ignore[attr-defined]

                for _attr, _default in _ACC_FORWARDED_ATTRS.items():
                    if hasattr(_acc, _attr):
                        setattr(_acc, _attr, _make_acc_forwarder(_attr, _default))
                if hasattr(_acc, "reset_accumulated_memory_stats"):
                    _acc.reset_accumulated_memory_stats = lambda device=None: None
                if hasattr(_acc, "set_stream"):
                    _acc.set_stream = lambda stream: torch.npu.set_stream(stream) if hasattr(torch, "npu") else None

                def _patched_gmi(device_index=None):
                    try:
                        if hasattr(torch, "npu") and hasattr(torch.npu, "get_memory_info"):
                            return torch.npu.get_memory_info(device_index)
                    except Exception:
                        pass
                    return (16 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024)

                _acc.get_memory_info = _patched_gmi  # type: ignore[attr-defined]
                _acc.empty_host_cache = lambda: None  # type: ignore[attr-defined]
                try:
                    import torch.accelerator.memory as _acc_mem

                    _acc_mem.get_memory_info = _patched_gmi  # type: ignore[attr-defined]
                    _acc_mem.empty_host_cache = lambda: None  # type: ignore[attr-defined]
                except Exception:
                    pass

                try:
                    import torch.accelerator.random as _acc_rand

                    _acc_rand.get_rng_state = lambda device=None: (
                        torch.npu.get_rng_state(device) if hasattr(torch, "npu") else torch.get_rng_state()
                    )
                    _acc_rand.get_rng_state_all = lambda: [
                        (torch.npu.get_rng_state(d) if hasattr(torch, "npu") else torch.get_rng_state())
                        for d in range(torch.npu.device_count() if hasattr(torch, "npu") else 1)
                    ]
                    _acc_rand.initial_seed = lambda device=None: torch.initial_seed()
                except Exception:
                    pass

                # Also patch _get_device_index
                try:
                    import torch.accelerator._utils as _au
                    _orig_gdi = getattr(_au, "_get_device_index", None)
                    if _orig_gdi:
                        def _patched_gdi(device, optional=False):
                            try:
                                if device is not None and _is_npu_device(device):
                                    dev = torch.device(device)
                                    return dev.index if dev.index is not None else 0
                            except Exception:
                                pass
                            return _orig_gdi(device, optional=optional)
                        _au._get_device_index = _patched_gdi  # type: ignore[attr-defined]
                except Exception:
                    pass
            except Exception as e:
                logger.debug(f"accelerator patch failed: {e}")

            try:
                assert torch.device("npu").type == "npu"
                assert torch.device("npu:0").type == "npu"
                return True
            except Exception:
                pass
    except Exception as e:
        logger.debug(f"privateuse1 rename failed: {e}")
    return False

