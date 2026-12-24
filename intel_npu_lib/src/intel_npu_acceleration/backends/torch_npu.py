"""torch.npu, torch.npu.amp, and torch.backends.npu module definitions."""

from __future__ import annotations

import logging
import sys
import time
import types
from typing import Any

import torch

from intel_npu_acceleration.utils import get_package_version as _package_version

from .accelerator_bridge import _get_device_module, _NPUProperties, _safe_device

logger = logging.getLogger("intel_npu_acceleration.backends.npu")

# ---------------------------------------------------------------------------
# torch.npu / torch.backends.npu
# ---------------------------------------------------------------------------

def _setup_torch_npu_module() -> None:
    device_mod = _get_device_module()

    if not hasattr(torch, "npu"):
        npu_module = types.ModuleType("torch.npu")

        # Core API — mirrors torch.cuda / torch.xpu
        npu_module.is_available = device_mod.is_available  # type: ignore[attr-defined]
        npu_module.device_count = device_mod.device_count  # type: ignore[attr-defined]
        npu_module.current_device = device_mod.current_device  # type: ignore[attr-defined]

        npu_module.set_device = device_mod.set_device  # type: ignore[attr-defined]
        npu_module.get_device_name = device_mod.get_device_name  # type: ignore[attr-defined]

        def _get_props(device=None):
            raw = device_mod.get_device_properties()
            return _NPUProperties(raw)

        npu_module.get_device_properties = _get_props  # type: ignore[attr-defined]
        npu_module.get_device_capability = lambda device=None: (1, 0)  # type: ignore[attr-defined]
        npu_module.empty_cache = device_mod.empty_cache  # type: ignore[attr-defined]
        npu_module.empty_host_cache = lambda: None  # type: ignore[attr-defined]
        npu_module.synchronize = device_mod.synchronize  # type: ignore[attr-defined]

        def _get_mem_info(device=None):
            if hasattr(device_mod, "mem_get_info"):
                return device_mod.mem_get_info(device)
            raw = device_mod.get_device_properties()
            total = int(raw.get("total_memory", 16 * 1024 * 1024 * 1024))
            alloc = int(raw.get("allocated_memory", 0))
            return (max(0, total - alloc), total)

        npu_module.mem_get_info = _get_mem_info  # type: ignore[attr-defined]
        npu_module.get_memory_info = _get_mem_info  # type: ignore[attr-defined]
        npu_module.memory_allocated = lambda device=None: 0  # type: ignore[attr-defined]
        npu_module.max_memory_allocated = lambda device=None: 0  # type: ignore[attr-defined]
        npu_module.memory_reserved = lambda device=None: 0  # type: ignore[attr-defined]
        npu_module.memory_cached = lambda device=None: 0  # type: ignore[attr-defined]
        npu_module.max_memory_cached = lambda device=None: 0  # type: ignore[attr-defined]
        npu_module.max_memory_reserved = lambda device=None: 0  # type: ignore[attr-defined]
        npu_module.memory_stats = lambda device=None: {}  # type: ignore[attr-defined]
        npu_module.reset_peak_memory_stats = lambda device=None: None  # type: ignore[attr-defined]
        npu_module.reset_accumulated_memory_stats = lambda device=None: None  # type: ignore[attr-defined]
        npu_module.can_device_access_peer = lambda dev, peer_dev: False  # type: ignore[attr-defined]

        # RNG — NPU shares host RNG (no separate state)
        npu_module.manual_seed = lambda seed: None  # type: ignore[attr-defined]
        npu_module.manual_seed_all = lambda seed: None  # type: ignore[attr-defined]
        npu_module.seed = lambda: 0  # type: ignore[attr-defined]
        npu_module.initial_seed = lambda: torch.initial_seed()  # type: ignore[attr-defined]
        npu_module._is_in_bad_fork = lambda: False  # type: ignore[attr-defined]
        npu_module.get_rng_state = lambda device=None: torch.get_rng_state()  # type: ignore[attr-defined]
        npu_module.set_rng_state = lambda state, device=None: torch.set_rng_state(state) if len(state) > 0 else None  # type: ignore[attr-defined]

        # AMP — NPU executes fp16 natively and auto-downcasts bf16 -> fp16 in graph mode
        npu_module.get_amp_supported_dtype = lambda: [torch.float16, torch.bfloat16]  # type: ignore[attr-defined]
        npu_module.is_bf16_supported = lambda: True  # type: ignore[attr-defined]
        npu_module.is_fp16_supported = lambda: True  # type: ignore[attr-defined]
        npu_module.get_autocast_dtype = lambda dtype=None: dtype or torch.float16  # type: ignore[attr-defined]

        # NPU hardware extensions
        npu_module.set_performance_hint = device_mod.set_performance_hint  # type: ignore[attr-defined]
        npu_module.get_performance_hint = device_mod.get_performance_hint  # type: ignore[attr-defined]
        npu_module.enable_turbo = device_mod.enable_turbo  # type: ignore[attr-defined]
        npu_module.get_turbo_state = device_mod.get_turbo_state  # type: ignore[attr-defined]
        npu_module.enable_sda = device_mod.enable_sda  # type: ignore[attr-defined]
        npu_module.set_eager_device = device_mod.set_eager_device  # type: ignore[attr-defined]
        npu_module.get_eager_device = device_mod.get_eager_device  # type: ignore[attr-defined]
        npu_module.set_property = device_mod.set_property  # type: ignore[attr-defined]
        npu_module.turbo = device_mod.turbo  # type: ignore[attr-defined]
        npu_module.performance_mode = device_mod.performance_mode  # type: ignore[attr-defined]

        # Device context: torch.npu.device(0) / with torch.npu.device(0):
        class _NPUDeviceContext:
            def __init__(self, device):
                if device is None:
                    self.idx = 0
                elif isinstance(device, str):
                    d = torch.device(device)
                    self.idx = d.index if d.index is not None else 0
                elif isinstance(device, torch.device):
                    self.idx = device.index if device.index is not None else 0
                else:
                    self.idx = int(device)
                count = device_mod.device_count()
                if self.idx < 0 or (count > 0 and self.idx >= count):
                    raise RuntimeError(f"Invalid device index {self.idx}, only {count} NPU device(s) available.")
                self.device = torch.device(f"npu:{self.idx}")
                self.prev = None

            def __enter__(self):
                self.prev = device_mod.current_device()
                device_mod.set_device(self.idx)
                return self.device

            def __exit__(self, *args):
                if self.prev is not None:
                    device_mod.set_device(self.prev)

        npu_module.device = _NPUDeviceContext  # type: ignore[attr-defined]

        # Stream / Event — API parity, Level Zero command queue
        class Stream:
            def __init__(self, device=None, priority=0):
                self.device = _safe_device(device if device is not None else "npu:0")
                self.priority = priority
                self.stream_id = 0
                self.device_index = self.device.index if self.device.index is not None else 0
                self.device_type = self.device.type
                self.native_handle = 0

            def __enter__(self):
                self._prev = getattr(torch.npu, "_current_stream_obj", None)
                torch.npu._current_stream_obj = self
                return self

            def __exit__(self, *args):
                torch.npu._current_stream_obj = getattr(self, "_prev", None)

            def is_capturing(self) -> bool:
                return False

            def synchronize(self):
                device_mod.synchronize()

            def query(self):
                return True

            def wait_stream(self, other):
                pass

            def wait_event(self, event):
                pass

            def record_event(self, event=None):
                if event is None:
                    event = Event()
                event.record(self)
                return event

            def __repr__(self):
                return f"<torch.npu.Stream device={self.device} priority={self.priority}>"

        class Event:
            def __init__(self, enable_timing=False, blocking=False, interprocess=False):
                self.enable_timing = enable_timing
                self._time = time.perf_counter()

            def record(self, stream=None):
                self._time = time.perf_counter()

            def wait(self, stream=None):
                pass

            def synchronize(self):
                pass

            def query(self):
                return True

            def elapsed_time(self, other):
                return (other._time - self._time) * 1000.0

            def __repr__(self):
                return "<torch.npu.Event>"

        class _StreamContext:
            def __init__(self, stream):
                self.stream = stream
                self.prev = None

            def __enter__(self):
                self.prev = getattr(torch.npu, "_current_stream_obj", None)
                if self.stream is not None:
                    torch.npu._current_stream_obj = self.stream
                return self.stream

            def __exit__(self, *args):
                torch.npu._current_stream_obj = self.prev

        npu_module.Stream = Stream  # type: ignore[attr-defined]
        npu_module.Event = Event  # type: ignore[attr-defined]
        _def_stream = Stream()
        npu_module._default_stream_obj = _def_stream  # type: ignore[attr-defined]
        npu_module._current_stream_obj = _def_stream  # type: ignore[attr-defined]
        npu_module.current_stream = lambda device=None: getattr(torch.npu, "_current_stream_obj", _def_stream)  # type: ignore[attr-defined]
        npu_module.default_stream = lambda device=None: getattr(torch.npu, "_default_stream_obj", _def_stream)  # type: ignore[attr-defined]

        def _set_stream(s):
            if s is not None:
                torch.npu._current_stream_obj = s

        npu_module.set_stream = _set_stream  # type: ignore[attr-defined]
        npu_module.stream = _StreamContext  # type: ignore[attr-defined]
        npu_module.is_initialized = lambda: True  # type: ignore[attr-defined]
        npu_module.init = lambda: None  # type: ignore[attr-defined]

        # AMP support — reuse host amp, NPU supports fp16/bf16
        try:
            import functools

            amp_kwargs: dict[str, Any] = {
                "autocast": lambda *a, **kw: torch.autocast(*a, device_type="npu", **kw),
                "GradScaler": (
                    functools.partial(torch.amp.GradScaler, device="npu")
                    if hasattr(torch, "amp")
                    else torch.cuda.amp.GradScaler  # type: ignore[attr-defined]
                ),
            }
            # torch.amp.custom_fwd/custom_bwd exist on torch>=2.4; binding
            # device_type up front mirrors torch.cuda.amp.custom_fwd/bwd.
            if hasattr(torch.amp, "custom_fwd"):
                amp_kwargs["custom_fwd"] = functools.partial(  # type: ignore[attr-defined]
                    torch.amp.custom_fwd, device_type="npu"
                )
            if hasattr(torch.amp, "custom_bwd"):
                amp_kwargs["custom_bwd"] = functools.partial(  # type: ignore[attr-defined]
                    torch.amp.custom_bwd, device_type="npu"
                )
            npu_module.amp = types.SimpleNamespace(**amp_kwargs)
        except Exception:
            pass

        torch.npu = npu_module  # type: ignore[attr-defined]
        sys.modules["torch.npu"] = npu_module
    else:
        _existing_npu = torch.npu
        if not hasattr(_existing_npu, "get_memory_info"):
            _existing_npu.get_memory_info = (
                lambda device=None: device_mod.mem_get_info(device)
                if hasattr(device_mod, "mem_get_info")
                else (16 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024)
            )
        if not hasattr(_existing_npu, "mem_get_info"):
            _existing_npu.mem_get_info = _existing_npu.get_memory_info

    if not hasattr(torch.backends, "npu"):
        backends_npu = types.ModuleType("torch.backends.npu")
        backends_npu.is_available = device_mod.is_available  # type: ignore[attr-defined]
        backends_npu.is_built = lambda: True  # type: ignore[attr-defined]
        backends_npu.version = _package_version  # type: ignore[attr-defined]
        backends_npu.matmul = types.SimpleNamespace(
            allow_tf32=False,
            allow_fp16_reduced_precision_reduction=True,
            allow_bf16_reduced_precision_reduction=True,
        )  # type: ignore[attr-defined]
        backends_npu.allow_tf32 = False  # type: ignore[attr-defined]
        # SDP flags for scaled dot product attention parity
        backends_npu.flash_sdp_enabled = lambda: True  # type: ignore[attr-defined]
        backends_npu.mem_efficient_sdp_enabled = lambda: True  # type: ignore[attr-defined]
        backends_npu.math_sdp_enabled = lambda: True  # type: ignore[attr-defined]
        backends_npu.preferred_linalg_library = lambda: "default"  # type: ignore[attr-defined]
        torch.backends.npu = backends_npu  # type: ignore[attr-defined]
        sys.modules["torch.backends.npu"] = backends_npu

