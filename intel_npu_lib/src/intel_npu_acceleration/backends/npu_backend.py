"""
Proper PyTorch Backend for Intel NPU — torch.device("npu"), torch.npu, torch.backends.npu, torch.accelerator

Makes `intel_npu_acceleration` a first-class PyTorch backend with full parity
to torch.cuda / torch.xpu:

    import torch
    import intel_npu_acceleration  # auto-registers
    assert torch.npu.is_available()
    assert torch.device("npu").type == "npu"
    assert torch.backends.npu.is_available()

    # Tensor creation & movement — zero-copy USM (CPU storage, NPU dispatch)
    x = torch.randn(3, 3, device="npu")
    assert x.is_npu
    y = torch.randn(3, 3).to("npu")
    assert y.is_npu
    z = x + y

    # Model — .to("npu") triggers torch.compile(backend="npu")
    model = torch.nn.Linear(10, 10).to("npu")
    out = model(torch.randn(2, 10, device="npu"))

    # Also supports torch.compile directly
    model2 = torch.compile(torch.nn.Linear(10, 10), backend="npu")
    out2 = model2(torch.randn(2, 10))

    # Streams & device context (API parity, NPU is single-queue but API-compatible)
    with torch.npu.device(0):
        s = torch.npu.Stream()
        with torch.npu.stream(s):
            out = model(x)
        s.synchronize()
    torch.npu.synchronize()
    torch.npu.empty_cache()

    # AMP / autocast
    with torch.autocast(device_type="npu", dtype=torch.float16):
        out = model(x.to(torch.float16))

    # Universal torch.accelerator (PyTorch 2.4+)
    assert torch.accelerator.is_available()
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()

Implements:
- rename_privateuse1_backend("npu") + generate_methods_for_privateuse1_backend
- torch.npu.* (is_available, device_count, get_device_name, get_device_properties, empty_cache,
               synchronize, set_device, memory_allocated, manual_seed, Stream/Event, device/stream
               context managers, amp, capability)
- torch.npu.amp.* (autocast, GradScaler, custom_fwd, custom_bwd)
- torch.backends.npu.* (is_available, is_built, version, matmul flags, allow_tf32, sdp flags)
- torch.accelerator bridge (synchronize, empty_cache, streams, device indices, memory queries)
- torch.Tensor.to("npu") & torch.Tensor.npu() & torch.Tensor.is_npu
- nn.Module.to("npu") & nn.Module.npu() → torch.compile(backend="npu")
- torch.*(device="npu") factories → CPU zero-copy with NPU tagging
"""


from __future__ import annotations

import logging

from .accelerator_bridge import (
    _get_device_module,
    _has_explicit_device,
    _is_npu_device,
    _NPUProperties,
    _register_privateuse1_backend,
    _safe_device,
)
from .monkey_patches import (
    _is_npu_property,
    _module_npu,
    _module_to_npu,
    _patch_tensor_factories,
    _setup_patches,
    _tensor_npu,
    _tensor_to_npu,
)
from .torch_npu import _setup_torch_npu_module

logger = logging.getLogger("intel_npu_acceleration.backends.npu")


def register_pytorch_backend() -> bool:
    """Register Intel NPU as a first-class PyTorch PrivateUse1 backend."""
    ok = _register_privateuse1_backend()
    try:
        _setup_torch_npu_module()
    except Exception as e:
        logger.warning(f"Failed to setup torch.npu: {e}")
    try:
        _setup_patches()
    except Exception as e:
        logger.warning(f"Failed to patch: {e}")
    return ok


__all__ = [
    "_NPUProperties",
    "_get_device_module",
    "_has_explicit_device",
    "_is_npu_device",
    "_is_npu_property",
    "_module_npu",
    "_module_to_npu",
    "_patch_tensor_factories",
    "_register_privateuse1_backend",
    "_safe_device",
    "_setup_patches",
    "_setup_torch_npu_module",
    "_tensor_npu",
    "_tensor_to_npu",
    "register_pytorch_backend",
]
