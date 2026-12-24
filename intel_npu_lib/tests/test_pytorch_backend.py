"""
Comprehensive test suite for PyTorch Backend Conformance for Intel NPU.

Verifies that `intel_npu_acceleration` behaves as a first-class PyTorch backend:
- torch.device("npu") & torch.device("npu:0")
- torch.npu.* API surface
- torch.backends.npu.* API surface
- torch.accelerator.* universal accelerator integration (PyTorch 2.4+)
- torch.Tensor.to("npu"), torch.Tensor.npu(), torch.Tensor.is_npu, and factory functions
- torch.nn.Module.to("npu") and torch.nn.Module.npu()
- torch.autocast(device_type="npu") and torch.amp.autocast("npu")
- torch.compile(model, backend="npu") and torch.compile(model, backend="intel_npu")
"""

import pytest
import torch
import torch.nn as nn
from torch.testing import assert_close

import intel_npu_acceleration as npu


@pytest.fixture(autouse=True)
def _isolate_npu_cache(tmp_path):
    """Redirect NPU cache to a temp directory so empty_cache() does not wipe workspace npu_cache."""
    prev_cache_dir = npu.get_cache_dir()
    npu.set_cache_dir(str(tmp_path / "npu_cache"))
    try:
        yield
    finally:
        if prev_cache_dir:
            npu.set_cache_dir(prev_cache_dir)


class TestPyTorchBackendConformance:
    # -----------------------------------------------------------------------
    # 1. Device Creation & Properties
    # -----------------------------------------------------------------------

    def test_torch_device_npu(self):
        """Verify torch.device('npu') and torch.device('npu:0') are valid devices."""
        dev = torch.device("npu")
        assert dev.type == "npu"

        dev0 = torch.device("npu:0")
        assert dev0.type == "npu"
        assert dev0.index == 0

    # -----------------------------------------------------------------------
    # 2. torch.npu API surface
    # -----------------------------------------------------------------------

    def test_torch_npu_module_apis(self):
        """Verify the full torch.npu API surface mirroring torch.cuda / torch.xpu."""
        assert hasattr(torch, "npu")
        if not npu.is_available():
            pytest.skip("Intel NPU not available — skipping NPU-specific test")
        assert torch.npu.is_available()
        assert torch.npu.device_count() >= 1
        assert torch.npu.current_device() == 0

        # set_device
        torch.npu.set_device(0)
        torch.npu.set_device("npu:0")
        torch.npu.set_device(torch.device("npu:0"))
        assert torch.npu.current_device() == 0

        # Top-level npu.set_device / npu.current_device
        npu.set_device(0)
        assert npu.current_device() == 0
        with pytest.raises(RuntimeError, match="Invalid device index"):
            npu.set_device(999)
        with pytest.raises(RuntimeError, match="Invalid device index"):
            npu.set_device(-1)
        with pytest.raises(RuntimeError, match="Invalid device index"):
            torch.npu.set_device(999)
        with pytest.raises(RuntimeError, match="Invalid device index"):
            torch.npu.set_device(-1)

        # Context manager device switching and validation
        with torch.npu.device(0):
            assert torch.npu.current_device() == 0
        with torch.npu.device("npu:0"):
            assert torch.npu.current_device() == 0
        with pytest.raises(RuntimeError, match="Invalid device index"):
            with torch.npu.device(999):
                pass
        with pytest.raises(RuntimeError, match="Invalid device index"):
            with torch.npu.device(-1):
                pass

        # Device name and properties
        name = torch.npu.get_device_name(0)
        assert isinstance(name, str)
        assert len(name) > 0

        props = torch.npu.get_device_properties(0)
        assert props.name == name
        assert props.major == 1
        assert props.minor == 0
        assert props.total_memory > 0
        assert props.multi_processor_count >= 1
        # Verify dict-like access for backward compatibility
        assert props["name"] == name

        # Capability
        cap = torch.npu.get_device_capability(0)
        assert cap == (1, 0)

        # Synchronize & Cache
        torch.npu.synchronize()
        if npu._C is not None and hasattr(npu._C, "get_cache_version"):
            v1 = npu._C.get_cache_version()
            torch.npu.empty_cache()
            v2 = npu._C.get_cache_version()
            assert v2 > v1
        else:
            torch.npu.empty_cache()

        # Memory stats & queries
        assert torch.npu.memory_allocated() == 0
        assert torch.npu.max_memory_allocated() == 0
        assert torch.npu.memory_reserved() == 0
        assert torch.npu.max_memory_reserved() == 0
        assert isinstance(torch.npu.memory_stats(), dict)
        torch.npu.reset_peak_memory_stats()

        free_mem, total_mem = torch.npu.mem_get_info()
        assert free_mem > 0
        assert total_mem > 0
        assert free_mem <= total_mem
        free_mem2, total_mem2 = torch.npu.get_memory_info()
        assert (free_mem2, total_mem2) == (free_mem, total_mem)

        # RNG
        torch.npu.manual_seed(42)
        torch.npu.manual_seed_all(42)
        assert isinstance(torch.npu.seed(), int)
        assert isinstance(torch.npu.initial_seed(), int)

        # Initialization
        assert torch.npu.is_initialized()
        torch.npu.init()

    def test_torch_npu_streams_and_events(self):
        """Verify Stream and Event abstractions and context managers."""
        stream = torch.npu.Stream()
        assert stream.query()
        stream.synchronize()

        event = torch.npu.Event(enable_timing=True)
        event.record(stream)
        assert event.query()
        event.synchronize()

        # Stream context
        with torch.npu.stream(stream):
            curr = torch.npu.current_stream()
            assert curr is stream

        # Device context
        with torch.npu.device(0):
            assert torch.npu.current_device() == 0

        # default_stream and set_stream
        def_s = torch.npu.default_stream()
        assert def_s is not None
        torch.npu.set_stream(def_s)

    def test_torch_npu_amp_support(self):
        """Verify AMP supported dtypes and helper queries."""
        supported = torch.npu.get_amp_supported_dtype()
        assert torch.float16 in supported
        assert torch.bfloat16 in supported
        assert torch.npu.is_fp16_supported()
        assert torch.npu.is_bf16_supported()
        assert torch.npu.get_autocast_dtype() == torch.float16

        # torch.npu.amp submodule
        assert hasattr(torch.npu, "amp")
        assert hasattr(torch.npu.amp, "autocast")
        assert hasattr(torch.npu.amp, "GradScaler")

    def test_torch_npu_amp_custom_fwd_bwd(self):
        """Verify torch.npu.amp.custom_fwd/custom_bwd decorate autograd Functions."""
        if not hasattr(torch.npu.amp, "custom_fwd"):
            pytest.skip("torch.amp.custom_fwd not available in this PyTorch build")

        class ScaledTanh(torch.autograd.Function):
            @staticmethod
            @torch.npu.amp.custom_fwd
            def forward(ctx, x, scale):
                ctx.scale = scale
                return torch.tanh(x) * scale

            @staticmethod
            @torch.npu.amp.custom_bwd
            def backward(ctx, grad_output):
                return grad_output * ctx.scale, None

        x = torch.randn(4, 4, requires_grad=True)
        with torch.autocast(device_type="npu", dtype=torch.float16):
            out = ScaledTanh.apply(x, 2.0)
        assert out.shape == (4, 4)
        out.sum().backward()
        assert x.grad is not None

    # -----------------------------------------------------------------------
    # 3. torch.backends.npu
    # -----------------------------------------------------------------------

    def test_torch_backends_npu(self):
        """Verify torch.backends.npu properties, version, and optimization flags."""
        assert hasattr(torch.backends, "npu")
        # Availability must mirror the library probe in every environment
        # (True on NPU hardware, False on hardware-less CI runners).
        assert torch.backends.npu.is_available() == npu.is_available()
        assert torch.backends.npu.is_built()
        # Version tracks the installed distribution, never a hardcoded string.
        from importlib.metadata import version as _dist_version

        assert torch.backends.npu.version() == _dist_version("intel_npu_acceleration")

        assert not torch.backends.npu.matmul.allow_tf32
        assert torch.backends.npu.matmul.allow_fp16_reduced_precision_reduction
        assert torch.backends.npu.matmul.allow_bf16_reduced_precision_reduction
        assert not torch.backends.npu.allow_tf32

        # SDP attention flags
        assert torch.backends.npu.flash_sdp_enabled()
        assert torch.backends.npu.mem_efficient_sdp_enabled()
        assert torch.backends.npu.math_sdp_enabled()
        assert torch.backends.npu.preferred_linalg_library() == "default"

    # -----------------------------------------------------------------------
    # 4. torch.accelerator Integration (PyTorch 2.4+)
    # -----------------------------------------------------------------------

    def test_torch_accelerator(self):
        """Verify integration with PyTorch's torch.accelerator abstraction."""
        if not hasattr(torch, "accelerator"):
            pytest.skip("torch.accelerator not available in this PyTorch build")

        import torch.accelerator as acc

        if not npu.is_available():
            pytest.skip("Intel NPU not available — skipping NPU-specific test")
        assert acc.is_available()
        assert acc.device_count() >= 1
        assert str(acc.current_accelerator()) == "npu"
        assert acc.current_device_index() == 0

        # Should execute cleanly without asserts
        acc.set_device_index(0)
        acc.synchronize()
        acc.empty_cache()

        stream = acc.current_stream()
        assert stream is not None

        # Memory queries
        assert acc.memory_allocated() == 0
        assert acc.max_memory_allocated() == 0
        assert acc.memory_reserved() == 0
        assert acc.max_memory_reserved() == 0
        assert isinstance(acc.memory_stats(), dict)
        acc.reset_peak_memory_stats()
        acc.reset_accumulated_memory_stats()

        # Universal accelerator memory info
        free_acc, total_acc = acc.get_memory_info()
        assert free_acc > 0
        assert total_acc > 0
        assert free_acc <= total_acc

        # Deprecation-safe index aliases
        assert acc.current_device_idx() == 0
        acc.set_device_idx(0)
        acc.empty_host_cache()

        # Device index context manager
        with acc.device_index(0):
            assert acc.current_device_index() == 0
        with acc.device_index(None):
            assert acc.current_device_index() == 0

        # Submodule parity
        if hasattr(acc, "memory"):
            assert acc.memory.get_memory_info() == (free_acc, total_acc)
        if hasattr(acc, "random"):
            rng = acc.random.get_rng_state()
            assert isinstance(rng, torch.Tensor)
            assert isinstance(acc.random.initial_seed(), int)

    # -----------------------------------------------------------------------
    # 5. Tensor Movement, Tagging & Factories
    # -----------------------------------------------------------------------

    def test_tensor_to_npu(self):
        """Verify torch.Tensor.to('npu') and movement behavior."""
        t = torch.randn(4, 4)
        assert not t.is_npu

        t_npu = t.to("npu")
        assert t_npu.is_npu
        assert t_npu.shape == (4, 4)
        assert_close(t_npu, t)

        # Target device torch.device("npu:0")
        t_dev = t.to(torch.device("npu:0"))
        assert t_dev.is_npu

        # Keyword device="npu"
        t_kw = t.to(device="npu")
        assert t_kw.is_npu

        # Preserving is_npu across dtype conversion
        t_fp16 = t_npu.to(torch.float16)
        assert t_fp16.is_npu
        assert t_fp16.dtype == torch.float16

        # Clearing is_npu when explicitly moved to cpu
        t_cpu = t_npu.to("cpu")
        assert not t_cpu.is_npu

    def test_tensor_npu_method(self):
        """Verify torch.Tensor.npu() method."""
        t = torch.randn(3, 5)
        t_npu = t.npu()
        assert t_npu.is_npu
        assert t_npu.shape == (3, 5)
        assert_close(t_npu, t)

    @pytest.mark.parametrize(
        ("factory", "args"),
        [
            (torch.empty, (3, 3)),
            (torch.zeros, (3, 3)),
            (torch.ones, (3, 3)),
            (torch.randn, (3, 3)),
            (torch.rand, (3, 3)),
            (torch.full, ((3, 3), 7.0)),
            (torch.arange, (0, 10)),
            (torch.eye, (4,)),
        ],
    )
    def test_tensor_factories_device_npu(self, factory, args):
        """Verify factory functions accept device='npu' and tag tensor as is_npu."""
        res = factory(*args, device="npu")
        assert res.is_npu

    def test_tensor_like_factories_device_npu(self):
        ref = torch.randn(2, 4)
        assert torch.empty_like(ref, device="npu").is_npu
        assert torch.zeros_like(ref, device="npu").is_npu
        assert torch.ones_like(ref, device="npu").is_npu
        assert torch.randn_like(ref, device="npu").is_npu

        # torch.tensor & torch.as_tensor
        t1 = torch.tensor([1.0, 2.0, 3.0], device="npu")
        assert t1.is_npu
        t2 = torch.as_tensor([4.0, 5.0, 6.0], device="npu")
        assert t2.is_npu

    # -----------------------------------------------------------------------
    # 6. Module Integration (.to("npu") and .npu())
    # -----------------------------------------------------------------------

    def test_module_to_npu_execution(self):
        """Verify model.to('npu') compiles and executes on NPU."""
        model = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 4),
        )
        x = torch.randn(2, 8, device="npu")
        compiled_model = model.to("npu")

        out = compiled_model(x)
        assert out.shape == (2, 4)

        # Second forward to verify cache hit
        out2 = compiled_model(x)
        assert_close(out, out2)

    def test_module_npu_method(self):
        """Verify model.npu() method."""
        model = nn.Linear(6, 3)
        compiled = model.npu()
        x = torch.randn(2, 6)
        out = compiled(x)
        assert out.shape == (2, 3)

    # -----------------------------------------------------------------------
    # 7. Autocast Context
    # -----------------------------------------------------------------------

    def test_autocast_npu(self):
        """Verify torch.autocast and torch.amp.autocast with npu device."""
        model = nn.Linear(8, 4).to("npu")
        x = torch.randn(2, 8, device="npu")

        with torch.autocast(device_type="npu", dtype=torch.float16):
            out = model(x)
            assert out.shape == (2, 4)

        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            with torch.amp.autocast("npu", dtype=torch.float16):
                out2 = model(x)
                assert out2.shape == (2, 4)

    # -----------------------------------------------------------------------
    # 8. TorchDynamo Backend Listing & Compilation
    # -----------------------------------------------------------------------

    def test_torch_dynamo_backends_registered(self):
        """Verify npu and intel_npu are discovered by TorchDynamo."""
        backends = torch._dynamo.list_backends()
        assert "npu" in backends
        assert "intel_npu" in backends

    def test_torch_compile_direct(self):
        """Verify torch.compile(model, backend='npu') and backend='intel_npu'."""
        model = nn.Linear(4, 2)
        x = torch.randn(2, 4)

        opt_npu = torch.compile(model, backend="npu")
        out1 = opt_npu(x)
        assert out1.shape == (2, 2)

        opt_intel = torch.compile(model, backend="intel_npu")
        out2 = opt_intel(x)
        assert out2.shape == (2, 2)
        assert_close(out1, out2)
