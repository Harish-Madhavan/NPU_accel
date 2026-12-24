"""Graph-mode compiler: TorchFX tracing -> OpenVINO IR -> NPU executables."""

__all__ = [
    "NPUTracer",
    "compile",
    "compile_to_npu",
    "export_openvino_ir",
    "export_compiled_model",
    "import_compiled_model",
    "clear_graph_cache",
]

import contextlib
import hashlib
import io
import logging
import operator
import os
import platform
import re
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any

import openvino as ov
import openvino.properties as ov_props
import openvino.properties.hint as ov_hints
import torch
import torch.fx

import intel_npu_acceleration as npu_lib
from intel_npu_acceleration._functional.utils import unpack_int4_packed
from intel_npu_acceleration.config import config as npu_config
from intel_npu_acceleration.exceptions import NPUCompilationError

from .graph_module import NPUDynamicGraphModule, NPUGraphModule
from .serialization import (
    export_compiled_model,
    export_openvino_ir,
    import_compiled_model,
)
from .transformations import (
    apply_pre_post_processing,
    fold_lifted_parameter_inputs,
    fold_scalar_parameter_inputs,
    freeze_inferred_reshape_dims,
    optimize_ov_model,
    reshape_model_inputs_to_static,
    serialize_openvino_model,
    transform_quantized_weights,
    transform_stateful_kv_cache,
)

logger = logging.getLogger(__name__)


class NPUTracer(torch.fx.Tracer):
    """Custom FX Tracer for Intel NPU."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from intel_npu_acceleration.functional import NPUStatefulKVCache, quantized_linear
        self._autowrap_function_ids.add(id(quantized_linear))
        self._stateful_kv_type = NPUStatefulKVCache

    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
        if isinstance(m, self._stateful_kv_type):
            return True
        if isinstance(m, torch.nn.Linear):
            weight = m._parameters.get("weight", None)
            if weight is not None and not isinstance(weight, torch.fx.Proxy):
                weight_data = getattr(weight, "data", None)
                if weight_data is not None and hasattr(weight_data, "dtype"):
                    if weight_data.dtype in [torch.int8, torch.uint8]:
                        return True
        return super().is_leaf_module(m, module_qualified_name)


# --- Global Cache for Compiled Graphs ---
_GRAPH_CACHE: OrderedDict = OrderedDict()
_MAX_GRAPH_CACHE_SIZE: int = npu_config.max_graph_cache_size
_GRAPH_CACHE_LOCK = threading.Lock()
_MODEL_FINGERPRINT_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_MODEL_FINGERPRINT_LOCK = threading.Lock()


def clear_graph_cache():
    """Clear all in-memory compiled model graphs from both Python and C++ backend caches."""
    with _GRAPH_CACHE_LOCK:
        _GRAPH_CACHE.clear()
    if npu_lib._C is not None and hasattr(npu_lib._C, "clear_cpp_model_cache"):
        try:
            npu_lib._C.clear_cpp_model_cache()
        except Exception:
            pass
    logger.info("In-memory NPU graph cache cleared.")


def _get_core():
    from ..device import _get_ov_core

    core = _get_ov_core()
    if core is None:
        raise RuntimeError("OpenVINO Core could not be initialized")
    return core



def _to_example_tuple(example_input: Any) -> tuple:
    """Normalize example input to a tuple."""
    if isinstance(example_input, torch.Tensor):
        return (example_input,)
    if isinstance(example_input, (tuple, list)):
        return tuple(example_input)
    return (example_input,)


def _to_converted_inputs(example_input_tuple: tuple) -> tuple:
    """Convert non-Tensor scalars to Tensors so torch.jit.trace works natively."""
    converted = []
    for val in example_input_tuple:
        if isinstance(val, torch.Tensor):
            converted.append(val)
        elif isinstance(val, bool):
            converted.append(torch.tensor(val, dtype=torch.bool))
        elif isinstance(val, int):
            converted.append(torch.tensor(val, dtype=torch.int64))
        elif isinstance(val, float):
            converted.append(torch.tensor(val, dtype=torch.float32))
        else:
            converted.append(val)
    return tuple(converted)


_INPLACE_TO_FUNCTIONAL = {
    operator.iadd: operator.add,
    operator.isub: operator.sub,
    operator.imul: operator.mul,
    operator.itruediv: operator.truediv,
}


def _normalize_intermediate_inplace_ops(traced: torch.fx.GraphModule) -> None:
    """Rewrite intermediate-only in-place ops (e.g. ResNet `out += identity`) to functional ops.

    Only rewrites when the mutated LHS is an intermediate activation with no
    other consumers, preserving semantics while avoiding unnecessary CPU splits.
    """
    changed = False
    for node in traced.graph.nodes:
        if node.op == "call_function" and node.target in _INPLACE_TO_FUNCTIONAL and node.args:
            lhs = node.args[0]
            if (
                isinstance(lhs, torch.fx.Node)
                and lhs.op not in ("placeholder", "get_attr")
                and len(lhs.users) == 1
            ):
                node.target = _INPLACE_TO_FUNCTIONAL[node.target]
                changed = True
    if changed:
        traced.recompile()


def _trace_model(model: torch.nn.Module) -> torch.fx.GraphModule:
    """Trace a model to a GraphModule (passthrough if already traced)."""
    if isinstance(model, torch.fx.GraphModule):
        _normalize_intermediate_inplace_ops(model)
        return model
    traced = torch.fx.GraphModule(model, NPUTracer().trace(model))
    _normalize_intermediate_inplace_ops(traced)
    return traced


def _sanitize_dynamo_inputs(example_input_tuple: tuple) -> tuple:
    """Sanitize SymInt / SymFloat / SymBool from PyTorch Dynamo dynamic shapes."""
    clean_inputs = []
    for val in example_input_tuple:
        if hasattr(val, "node") and not isinstance(val, torch.Tensor):
            try:
                clean_inputs.append(int(val))
            except Exception:
                try:
                    clean_inputs.append(float(val))
                except Exception:
                    clean_inputs.append(1)
        else:
            clean_inputs.append(val)
    return tuple(clean_inputs)


@contextlib.contextmanager
def _dequantized_linears(traced: torch.fx.GraphModule) -> Iterator[dict]:
    """Temporarily dequantize int8/uint8 Linear weights for OpenVINO conversion.

    Preserves per-channel scale / zero-point broadcasting semantics:
    Tensor scales are kept as Tensors (not forced to scalar).

    Yields the map of submodule -> original weight data so callers can be
    sure restoration happens even if conversion raises.
    """
    quantized_weights: dict = {}
    try:
        for submod in traced.modules():
            if isinstance(submod, torch.nn.Linear):
                weight = submod._parameters.get("weight", None)
                if weight is None or getattr(weight, "data", None) is None:
                    continue
                if weight.data.dtype == torch.int8:
                    quantized_weights[submod] = weight.data
                    scale = getattr(submod, "weight_scale", 1.0)
                    w_f = weight.data.float()
                    if isinstance(scale, torch.Tensor) and scale.ndim == 3:
                        out_f, in_f = w_f.shape
                        w_f = (w_f.reshape(out_f, scale.shape[1], -1) * scale).reshape(out_f, in_f)
                    else:
                        w_f = w_f * scale
                    submod.weight.data = w_f
                elif weight.data.dtype == torch.uint8:
                    quantized_weights[submod] = weight.data
                    scale = getattr(submod, "weight_scale", 1.0)
                    zp = getattr(submod, "weight_zero_point", 0.0)
                    w_unpacked = unpack_int4_packed(weight.data)
                    zp_val = zp.float() if isinstance(zp, torch.Tensor) else float(zp)
                    if isinstance(scale, torch.Tensor) and scale.ndim == 3:
                        out_f, in_f = w_unpacked.shape
                        w_f = ((w_unpacked.reshape(out_f, scale.shape[1], -1) - zp_val) * scale).reshape(out_f, in_f)
                    else:
                        w_f = (w_unpacked - zp_val) * scale
                    submod.weight.data = w_f
        yield quantized_weights
    finally:
        for submod, w_data in quantized_weights.items():
            submod.weight.data = w_data


_BF16_DOWNCAST_WARNED = False


@contextlib.contextmanager
def _bfloat16_as_fp16(traced: torch.fx.GraphModule, model: torch.nn.Module) -> Iterator[None]:
    """Temporarily cast bfloat16 parameters/buffers to float16 for OpenVINO conversion.

    Intel NPU vpux-compiler and NumPy lack native bfloat16 tensor support;
    converting bfloat16 graphs to float16 lets bfloat16 PyTorch models run
    natively on NPU without crashing.
    """
    global _BF16_DOWNCAST_WARNED
    saved: list[tuple[Any, torch.Tensor]] = []
    seen: set[int] = set()
    try:
        for root in (traced, model):
            if root is None:
                continue
            for mod in root.modules():
                for param in mod._parameters.values():
                    if param is not None and id(param) not in seen and getattr(param, "data", None) is not None:
                        seen.add(id(param))
                        if param.data.dtype == torch.bfloat16:
                            saved.append((param, param.data))
                            param.data = param.data.to(torch.float16)
                for buf in mod._buffers.values():
                    if buf is not None and id(buf) not in seen and getattr(buf, "data", None) is not None:
                        seen.add(id(buf))
                        if buf.data.dtype == torch.bfloat16:
                            saved.append((buf, buf.data))
                            buf.data = buf.data.to(torch.float16)
        if saved and not _BF16_DOWNCAST_WARNED:
            _BF16_DOWNCAST_WARNED = True
            logger.warning(
                "Downcasting bfloat16 tensors to float16 for Intel NPU compilation; "
                "values outside FP16 range (+/-65504) may overflow."
            )
        yield
    finally:
        for obj, orig_data in saved:
            obj.data = orig_data


def _collect_stateful_modules(model: torch.nn.Module, traced: torch.fx.GraphModule) -> list:
    """Collect NPUStatefulKVCache submodules in topological order."""
    from intel_npu_acceleration.functional import NPUStatefulKVCache

    stateful_modules = []
    for node in traced.graph.nodes:
        if node.op == "call_module":
            submod = model
            try:
                for atom in node.target.split("."):
                    submod = getattr(submod, atom)
            except AttributeError:
                continue
            if isinstance(submod, NPUStatefulKVCache):
                stateful_modules.append(submod)
    return stateful_modules


def _detect_precision(model: torch.nn.Module, example_input: Any) -> str:
    """Return "fp16" if model parameters or example inputs use half precision, else "auto"."""
    candidates: list[Any] = (
        list(example_input) if isinstance(example_input, (tuple, list)) else [example_input]
    )
    if any(
        isinstance(x, torch.Tensor) and x.dtype in (torch.float16, torch.bfloat16)
        for x in candidates
    ):
        return "fp16"
    if hasattr(model, "parameters"):
        try:
            for p in model.parameters():
                if p.dtype in (torch.float16, torch.bfloat16):
                    return "fp16"
        except Exception:
            pass
    return "auto"


def _model_state_fingerprint(model: torch.nn.Module) -> str:
    """Hash parameters and buffers so equal FX structure cannot alias weights."""
    try:
        state = model.state_dict()
    except Exception:
        return "state-unavailable"
    try:
        signature = tuple(
            (name, value.data_ptr(), value._version, tuple(value.shape), str(value.dtype))
            for name, value in state.items()
            if isinstance(value, torch.Tensor)
        )
    except (RuntimeError, TypeError):
        signature = None
    if signature is not None:
        with _MODEL_FINGERPRINT_LOCK:
            cached = _MODEL_FINGERPRINT_CACHE.get(model)
            if cached is not None and cached[0] == signature:
                return cached[1]

    digest = hashlib.sha256()
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(repr(tuple(tensor.shape)).encode())
        try:
            raw = tensor.int_repr() if tensor.is_quantized else tensor.view(torch.uint8)
            digest.update(memoryview(raw.numpy()))
            if tensor.is_quantized:
                digest.update(str(tensor.qscheme()).encode())
                digest.update(repr(tensor.q_scale() if tensor.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric) else tensor.q_per_channel_scales().tolist()).encode())
                digest.update(repr(tensor.q_zero_point() if tensor.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric) else tensor.q_per_channel_zero_points().tolist()).encode())
        except (RuntimeError, TypeError):
            digest.update(repr(tensor).encode())
    fingerprint = digest.hexdigest()
    if signature is not None:
        with _MODEL_FINGERPRINT_LOCK:
            _MODEL_FINGERPRINT_CACHE[model] = (signature, fingerprint)
    return fingerprint


def _trace_and_convert_to_ov(
    model: torch.nn.Module,
    example_input: Any,
    stateful: bool = False,
    precision: str = "auto",
    traced: torch.fx.GraphModule | None = None,
    example_input_tuple: tuple | None = None,
) -> tuple[Any, torch.fx.GraphModule, tuple, list]:
    """Shared trace → OpenVINO IR pipeline for compile and IR export.

    Traces the model (unless ``traced`` is given), converts via the OpenVINO
    frontend, folds scalar inputs, freezes static shapes, binds stateful
    KV-cache nodes, and runs graph optimizations. Returns ``(ov_model,
    traced, input_tuple, placeholder_names)``.
    """
    if example_input_tuple is None:
        example_input_tuple = _to_example_tuple(example_input)
    if traced is None:
        traced = _trace_model(model)
    converted_inputs = tuple(
        t.to(torch.float16) if isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16 else t
        for t in _to_converted_inputs(example_input_tuple)
    )
    all_placeholder_names = [n.name for n in traced.graph.nodes if n.op == "placeholder"]
    with _dequantized_linears(traced), _bfloat16_as_fp16(traced, model):
        ov_model = _convert_to_ov_model(model, converted_inputs)
        ov_model = fold_scalar_parameter_inputs(
            ov_model, example_input_tuple, all_placeholder_names
        )
        reshape_model_inputs_to_static(
            ov_model, example_input_tuple, all_placeholder_names
        )
        freeze_inferred_reshape_dims(ov_model)
        ov_model, _ = fold_lifted_parameter_inputs(
            ov_model, example_input_tuple, all_placeholder_names
        )
    stateful_modules = _collect_stateful_modules(model, traced)
    ov_model = transform_stateful_kv_cache(ov_model, stateful, stateful_modules)
    ov_model = optimize_ov_model(ov_model, precision=precision)
    # Run AFTER optimize_ov_model so ConstantFolding does not fold QDQ back into dense FP16 constants.
    ov_model = transform_quantized_weights(ov_model, model)
    return ov_model, traced, example_input_tuple, all_placeholder_names


def _convert_to_ov_model(model: torch.nn.Module, converted_inputs: tuple) -> Any:
    """Convert a PyTorch model via OpenVINO frontend.

    Suppresses the known `torch.jit.trace is deprecated` FutureWarning that
    OpenVINO emits internally during conversion.
    """
    from intel_npu_acceleration.functional import _compilation_context

    with _compilation_context():
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="`torch.jit.trace` is deprecated.*",
                    category=FutureWarning,
                )
                warnings.filterwarnings(
                    "ignore",
                    message="`torch.jit.trace_method` is deprecated.*",
                    category=FutureWarning,
                )
                try:
                    return ov.convert_model(model, example_input=converted_inputs)
                except Exception as direct_err:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            traced_jit = torch.jit.trace(model, converted_inputs, check_trace=False)
                            return ov.convert_model(traced_jit)
                    except Exception as fallback_err:
                        raise direct_err from fallback_err
        except Exception as e:
            raise NPUCompilationError(f"Failed to natively convert PyTorch model: {e}") from e


# Level Zero utilization properties shared by graph-mode compiles.
# Mirrors the C++ backend global props so both paths get identical treatment.
# Keys rejected by the driver at compile time are dropped adaptively (see
# _compile_with_ladder) and remembered for the rest of the session.
_NPU_L0_PROPS: dict[str, str] = {
    "NPU_USE_SDA": "YES",
    "NPU_TURBO": "YES",
    "NPU_TILES": "2",
    "NPU_DISABLE_IDLE_MEMORY_PRUNING": "YES",
    "NPU_RUN_INFERENCES_SEQUENTIALLY": "NO",
    "NPU_DEFER_WEIGHTS_LOAD": "YES",
    "NPU_QDQ_OPTIMIZATION": "YES",
    "NPU_QDQ_OPTIMIZATION_AGGRESSIVE": "YES",
    "NPU_COMPILATION_MODE_PARAMS": "optimization-level=2",
}

# Options the driver refused in this session ("Option 'X' is not supported").
# Populated adaptively so each rejection is only paid once per session.
_DROPPED_NPU_KEYS: set[str] = set()
_DROPPED_KEYS_LOCK = threading.Lock()

# e.g. "[ NOT_FOUND ] Option 'NPU_BACKEND_TYPE' is not supported for current configuration"
_UNSUPPORTED_OPT_RE = re.compile(r"Option '([^']+)' is not supported")


def _remember_dropped_key(error: Exception) -> str | None:
    """Record a driver-rejected config key from a compile error, if identifiable."""
    match = _UNSUPPORTED_OPT_RE.search(str(error))
    if not match:
        return None
    key = match.group(1)
    with _DROPPED_KEYS_LOCK:
        if key in _DROPPED_NPU_KEYS:
            return None  # already dropped; retrying won't help
        _DROPPED_NPU_KEYS.add(key)
    logger.warning(f"NPU driver rejected config key '{key}'; dropping it for this session.")
    return key


def _live_l0_props() -> dict[str, str]:
    """Return L0 props minus session-dropped keys."""
    with _DROPPED_KEYS_LOCK:
        dropped = set(_DROPPED_NPU_KEYS)
    if not dropped:
        return dict(_NPU_L0_PROPS)
    return {k: v for k, v in _NPU_L0_PROPS.items() if k not in dropped}


def _perf_mode(hint: str) -> Any:
    """Map a hint string to a typed PerformanceMode (CUMULATIVE supported)."""
    if hint == "THROUGHPUT":
        return ov_hints.PerformanceMode.THROUGHPUT
    if hint == "CUMULATIVE_THROUGHPUT":
        return ov_hints.PerformanceMode.CUMULATIVE_THROUGHPUT
    return ov_hints.PerformanceMode.LATENCY


def _build_npu_config(
    performance_hint: str,
    num_streams: int,
    precision: str = "auto",
    op_count: int = 0,
    has_quantized: bool = False,
) -> dict:
    """Build the OpenVINO/NPU compile config with graceful fallback.

    Respects ``precision="fp32"`` (omits the FP16 inference hint instead of
    forcing half precision) and maps ``CUMULATIVE_THROUGHPUT`` explicitly
    instead of silently degrading to LATENCY.
    """
    use_fp16 = str(precision).lower() not in ("fp32", "f32")
    streams = num_streams if performance_hint in ("THROUGHPUT", "CUMULATIVE_THROUGHPUT") else None
    l0_props = _live_l0_props()
    # Deep/dense float graphs (e.g. DenseNet-121) can hang >120s in vpux-compiler
    # under optimization-level=2 and NPU_QDQ_OPTIMIZATION_AGGRESSIVE=YES.
    if op_count > npu_config.large_graph_op_threshold:
        if "NPU_COMPILATION_MODE_PARAMS" in l0_props:
            l0_props["NPU_COMPILATION_MODE_PARAMS"] = "optimization-level=1"
        if not has_quantized:
            l0_props.pop("NPU_QDQ_OPTIMIZATION", None)
            l0_props.pop("NPU_QDQ_OPTIMIZATION_AGGRESSIVE", None)
    try:
        config = {
            ov_hints.performance_mode(): _perf_mode(performance_hint),
            ov_hints.model_priority(): ov_hints.Priority.HIGH,
            ov_hints.execution_mode(): ov_hints.ExecutionMode.PERFORMANCE,
            **l0_props,
        }
        if use_fp16:
            config[ov_hints.inference_precision()] = ov_props.element.f16
        if streams is not None:
            config[ov_props.streams.num()] = streams
        return config
    except Exception:
        config = {
            "PERFORMANCE_HINT": performance_hint,
            "MODEL_PRIORITY": "HIGH",
            **l0_props,
        }
        if use_fp16:
            config["INFERENCE_PRECISION_HINT"] = "f16"
        if streams is not None:
            config["NUM_STREAMS"] = str(streams)
        return config


def _minimal_npu_config(performance_hint: str, num_streams: int, precision: str = "auto") -> dict:
    """Minimal fallback config (perf mode + precision + streams only).

    Used as the middle rung of the compile fallback ladder when the full
    Level Zero property set is rejected by an older driver.
    """
    use_fp16 = str(precision).lower() not in ("fp32", "f32")
    try:
        config = {ov_hints.performance_mode(): _perf_mode(performance_hint)}
        if use_fp16:
            config[ov_hints.inference_precision()] = ov_props.element.f16
        if performance_hint in ("THROUGHPUT", "CUMULATIVE_THROUGHPUT"):
            config[ov_props.streams.num()] = num_streams
        return config
    except Exception:
        config = {"PERFORMANCE_HINT": performance_hint}
        if use_fp16:
            config["INFERENCE_PRECISION_HINT"] = "f16"
        if performance_hint in ("THROUGHPUT", "CUMULATIVE_THROUGHPUT"):
            config["NUM_STREAMS"] = str(num_streams)
        return config


def _try_compile_once(core: Any, ov_model: Any, target_device: str, config: dict) -> Any:
    """Attempt one compile, preferring the Level Zero RemoteContext on NPU."""
    if target_device == "NPU":
        try:
            # Bind directly to the Level Zero RemoteContext
            l0_context = core.get_default_context("NPU")
            return core.compile_model(ov_model, l0_context, config)
        except Exception as e_ctx:
            logger.debug(f"Level Zero RemoteContext compile fallback to target_device string: {e_ctx}")
            return core.compile_model(ov_model, target_device, config)
    return core.compile_model(ov_model, target_device, config)


def _compile_with_ladder(
    core: Any,
    ov_model: Any,
    target_device: str,
    performance_hint: str,
    num_streams: int,
    precision: str,
    config: dict,
    op_count: int = 0,
    has_quantized: bool = False,
) -> Any:
    """Compile with an adaptive fallback ladder.

    Full L0 config (minus session-dropped keys) -> drop each newly rejected
    key and retry -> minimal (perf+precision) -> bare. Keeps working on older
    drivers while preserving as much utilization tuning as the driver accepts.
    """
    if target_device != "NPU":
        return _try_compile_once(core, ov_model, target_device, config)

    attempts = len(_NPU_L0_PROPS) + 1  # bounded: one retry per droppable L0 key
    current = dict(config)
    for _ in range(attempts):
        try:
            return _try_compile_once(core, ov_model, target_device, current)
        except Exception as e:
            dropped = _remember_dropped_key(e)
            if dropped is None:
                break
            current = _build_npu_config(
                performance_hint, num_streams, precision, op_count=op_count, has_quantized=has_quantized
            )
            logger.warning(f"NPU compile rejected key '{dropped}'; retrying without it.")
    else:
        raise NPUCompilationError("NPU compile failed after exhausting adaptive config retries.")

    try:
        return _try_compile_once(
            core, ov_model, target_device, _minimal_npu_config(performance_hint, num_streams, precision)
        )
    except Exception as e2:
        logger.warning(f"NPU minimal-config compile failed ({e2}); retrying bare.")
        return _try_compile_once(core, ov_model, target_device, {})


def _find_unsupported_nodes(traced: torch.fx.GraphModule, model: torch.nn.Module) -> list[str]:
    """Return human-readable descriptions of FX nodes not supported by OpRegistry."""
    from intel_npu_acceleration.registry import OpRegistry

    unsupported: list[str] = []
    for node in traced.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        if not OpRegistry.is_node_supported(node, model):
            unsupported.append(f"{node.name} ({node.op}: {node.target})")
    return unsupported


def _build_graph_cache_key(
    traced: torch.fx.GraphModule,
    model: torch.nn.Module,
    example_input_tuple: tuple,
    preprocess_config: dict | None,
    stateful: bool,
    performance_hint: str,
    num_streams: int,
    precision: str,
    clone_outputs: bool,
) -> str:
    """Compute a deterministic SHA-256 cache key for a traced FX graph and compile config."""
    input_meta = [
        (tuple(t.shape), str(t.dtype)) if isinstance(t, torch.Tensor) else type(t).__name__
        for t in example_input_tuple
    ]
    lifted_sig = (
        tuple(
            (i, id(t), None if t.is_inference() else t._version)
            for i, (n, t) in enumerate(
                zip((nd for nd in traced.graph.nodes if nd.op == "placeholder"), example_input_tuple, strict=False)
            )
            if ("_parameters_" in n.name or "_buffers_" in n.name) and isinstance(t, torch.Tensor)
        )
        if not torch.is_grad_enabled()
        else ()
    )
    key_raw = (
        f"graph-cache-v2_{traced.graph}_{input_meta}_{preprocess_config}_{stateful}_"
        f"{performance_hint}_{num_streams}_{precision}_{clone_outputs}_"
        f"weights={_model_state_fingerprint(model)}_lifted={lifted_sig}_"
        f"torch={torch.__version__}_openvino={ov.__version__}_"
        f"platform={platform.platform()}"
    )
    return hashlib.sha256(key_raw.encode()).hexdigest()


def _lookup_graph_cache(
    key: str,
    performance_hint: str,
    num_streams: int,
    clone_outputs: bool,
    all_placeholder_names: list[str],
) -> NPUGraphModule | None:
    """Return a cached NPUGraphModule on hit (updating LRU order), or None on miss."""
    with _GRAPH_CACHE_LOCK:
        if key not in _GRAPH_CACHE:
            return None
        logger.info("Cache hit! Using pre-compiled graph model.")
        compiled_entry = _GRAPH_CACHE.pop(key)
        _GRAPH_CACHE[key] = compiled_entry
        return NPUGraphModule(
            compiled_entry["model"],
            compiled_entry["input_names"],
            performance_hint,
            num_streams,
            clone_outputs,
            all_placeholder_names=all_placeholder_names,
            folded_guards=compiled_entry.get("folded_guards"),
            fallback_module=compiled_entry.get("fallback_module"),
        )


def _schedule_disk_cache_cleanup() -> None:
    """Run old disk-cache blob pruning in a background daemon thread."""
    try:
        max_mb = npu_config.disk_cache_cleanup_size_mb
        max_files = npu_config.disk_cache_cleanup_files

        def _cleanup() -> None:
            try:
                npu_lib.clean_old_cache(max_size_mb=max_mb, max_files=max_files)
            except Exception as e:
                logger.debug("Disk cache cleanup failed: %s", e)

        threading.Thread(target=_cleanup, name="npu-cache-cleanup", daemon=True).start()
    except Exception as e:
        logger.debug("Disk cache cleanup scheduling failed: %s", e)


def _compile_and_cache_ov(
    key: str,
    model: torch.nn.Module,
    traced: torch.fx.GraphModule,
    example_input_tuple: tuple,
    performance_hint: str,
    num_streams: int,
    clone_outputs: bool,
    preprocess_config: dict | None,
    stateful: bool,
    precision: str,
    all_placeholder_names: list[str],
) -> NPUGraphModule:
    """Convert traced model to OpenVINO IR, apply PPP, compile on NPU/CPU, and cache."""
    ov_model, _, _, _ = _trace_and_convert_to_ov(
        model,
        example_input_tuple,
        stateful=stateful,
        precision=precision,
        traced=traced,
        example_input_tuple=example_input_tuple,
    )

    if preprocess_config:
        try:
            ov_model = apply_pre_post_processing(ov_model, preprocess_config)
            logger.info("Successfully offloaded Pre-Post Processing (PPP) pipeline to NPU hardware.")
        except Exception as e:
            logger.warning(f"Failed to apply PrePostProcessor: {e}. Proceeding with standard NPU graph.")

    core = _get_core()
    if not any("NPU" in d for d in core.available_devices):
        logger.warning("Intel NPU not detected. Falling back to CPU for execution.")
        target_device = "CPU"
        config: dict[str, Any] = {}
    else:
        target_device = "NPU"
        op_count = len(ov_model.get_ops()) if hasattr(ov_model, "get_ops") else 0
        has_quantized = any(
            getattr(p, "dtype", None) in (torch.int8, torch.uint8)
            for p in model.parameters()
        ) if hasattr(model, "parameters") else False
        config = _build_npu_config(
            performance_hint, num_streams, precision, op_count=op_count, has_quantized=has_quantized
        )

    logger.debug(f"Compiling model for {target_device}...")
    compiled = _compile_with_ladder(
        core,
        ov_model,
        target_device,
        performance_hint,
        num_streams,
        precision,
        config,
        op_count=op_count if target_device == "NPU" else 0,
        has_quantized=has_quantized if target_device == "NPU" else False,
    )

    input_names = [p.any_name for p in ov_model.inputs]
    folded_guards = (
        [
            (i, weakref.ref(t), t._version)
            for i, (pname, t) in enumerate(zip(all_placeholder_names, example_input_tuple, strict=False))
            if ("_parameters_" in pname or "_buffers_" in pname)
            and isinstance(t, torch.Tensor)
            and not t.is_inference()
            and t.device.type == "cpu"
        ]
        if not torch.is_grad_enabled()
        else []
    )
    with _GRAPH_CACHE_LOCK:
        if len(_GRAPH_CACHE) >= _MAX_GRAPH_CACHE_SIZE:
            _GRAPH_CACHE.popitem(last=False)
        _GRAPH_CACHE[key] = {
            "model": compiled,
            "input_names": input_names,
            "folded_guards": folded_guards,
            "fallback_module": traced,
        }

    _schedule_disk_cache_cleanup()
    return NPUGraphModule(
        compiled,
        input_names,
        performance_hint,
        num_streams,
        clone_outputs,
        all_placeholder_names=all_placeholder_names,
        folded_guards=folded_guards,
        fallback_module=traced,
    )


def compile(model: torch.nn.Module, example_input: Any, *args: Any, **kwargs: Any) -> torch.nn.Module:
    """Compile a PyTorch model for hardware-accelerated execution on Intel NPU.

    Convenience wrapper around `compile_to_npu`.

    Args:
        model (torch.nn.Module): PyTorch module to compile.
        example_input (Any): Example input tensor or tuple of tensors for graph shape discovery.
        *args: Positional arguments forwarded to `compile_to_npu`.
        **kwargs: Keyword arguments forwarded to `compile_to_npu`.

    Returns:
        torch.nn.Module: An optimized NPUGraphModule executing on the Intel NPU.
    """
    return compile_to_npu(model, example_input, *args, **kwargs)


def compile_to_npu(
    model: torch.nn.Module,
    example_input: Any,
    performance_hint: str | None = None,
    num_streams: int = 1,
    strict: bool = False,
    dynamic_buckets: bool = False,
    bucket_sizes: list[int] | None = None,
    dynamic_dim: int = 1,
    clone_outputs: bool = True,
    preprocess_config: dict | None = None,
    stateful: bool = False,
    precision: str = "auto",
) -> torch.nn.Module:
    """Compile a PyTorch neural network module into a fused Intel NPU hardware executable.

    Traces the computational graph using `torch.fx`, maps supported operator subgraphs to
    OpenVINO IR, applies hardware-level constant folding and layout transformations, and compiles
    directly into the Intel Level Zero NPU runtime.

    Args:
        model (torch.nn.Module): PyTorch module or GraphModule to compile.
        example_input (Any): Sample input tensor or tuple of tensors used for graph tracing and shape discovery.
        performance_hint (str, optional): Target performance mode: 'LATENCY', 'THROUGHPUT', or 'CUMULATIVE_THROUGHPUT'. Defaults to the global hint from `npu.set_performance_hint()` ('LATENCY').
        num_streams (int, optional): Number of parallel execution streams / command queues for throughput pipelining. Defaults to 1.
        strict (bool, optional): If True, raises `NPUCompilationError` on any unsupported operation. If False, enables automatic hybrid graph partitioning with CPU fallback. Defaults to False.
        dynamic_buckets (bool, optional): Enables static bucket dispatch for variable sequence/batch lengths. Defaults to False.
        bucket_sizes (Optional[List[int]], optional): Custom bucket dimensions when `dynamic_buckets=True`. Defaults to powers of 2.
        dynamic_dim (int, optional): The tensor axis index that varies dynamically (e.g. sequence length dim=1). Defaults to 1.
        clone_outputs (bool, optional): If True, clones output tensors to decouple memory from leased backend buffers. Defaults to True.
        preprocess_config (Optional[dict], optional): Hardware Pre-Post Processing (PPP) configuration dictionary. Defaults to None.
        stateful (bool, optional): Enables stateful KV-cache register binding for autoregressive generation. Defaults to False.
        precision (str, optional): Computation precision ('auto', 'fp16', 'fp32'). Defaults to 'auto'.

    Returns:
        torch.nn.Module: An optimized `NPUGraphModule` or `NPUDynamicGraphModule`.

    Raises:
        NPUCompilationError: If graph conversion fails and `strict=True`.

    Examples:
        >>> import torch
        >>> import intel_npu_acceleration as npu
        >>> model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU())
        >>> x = torch.randn(1, 32)
        >>> npu_model = npu.compile_to_npu(model, x, performance_hint="LATENCY")
        >>> out = npu_model(x)
    """
    if performance_hint is None:
        from intel_npu_acceleration.device import get_performance_hint

        performance_hint = get_performance_hint()

    if dynamic_buckets and not isinstance(model, NPUDynamicGraphModule):
        return NPUDynamicGraphModule(
            model=model,
            example_input=example_input,
            performance_hint=performance_hint,
            num_streams=num_streams,
            strict=strict,
            bucket_sizes=bucket_sizes,
            dynamic_dim=dynamic_dim,
            clone_outputs=clone_outputs,
            preprocess_config=preprocess_config,
        )

    # Automatic dtype inspection from standard PyTorch model and tensors
    if precision == "auto":
        precision = _detect_precision(model, example_input)

    # Compiler Performance Intelligence Logging
    if performance_hint == "LATENCY" and num_streams == 1:
        logger.info(
            "[NPU Intelligence] Configuration: LATENCY mode with a single stream. "
            "Tip: For maximum NPU core saturation and throughput (up to 4x utilization boost), "
            "compile with performance_hint='THROUGHPUT' and num_streams=2+ to enable pipelined "
            "multi-stream parallel NPU execution!"
        )

    logger.debug("Starting NPU Compilation...")
    try:
        traced = _trace_model(model)
        example_input_tuple = _sanitize_dynamo_inputs(_to_example_tuple(example_input))

        unsupported_nodes = _find_unsupported_nodes(traced, model)
        if unsupported_nodes:
            if strict:
                raise NPUCompilationError(
                    f"Unsupported operators detected in strict compilation mode: {', '.join(unsupported_nodes)}"
                )
            logger.info(
                "Unsupported operators detected. Enabling Automated Hybrid Graph Partitioning & CPU Fallback..."
            )
            from .partitioner import partition_and_compile_hybrid
            return partition_and_compile_hybrid(
                model=model,
                traced=traced,
                example_input_tuple=example_input_tuple,
                performance_hint=performance_hint,
                num_streams=num_streams,
                dynamic_buckets=dynamic_buckets,
                bucket_sizes=bucket_sizes,
                dynamic_dim=dynamic_dim,
                clone_outputs=clone_outputs,
                preprocess_config=preprocess_config,
            )

        key = _build_graph_cache_key(
            traced, model, example_input_tuple, preprocess_config,
            stateful, performance_hint, num_streams, precision, clone_outputs,
        )
        logger.debug(f"Generated Graph cache key: {key}")

        all_placeholder_names = [node.name for node in traced.graph.nodes if node.op == "placeholder"]
        cached = _lookup_graph_cache(
            key, performance_hint, num_streams, clone_outputs, all_placeholder_names
        )
        if cached is not None:
            return cached

        return _compile_and_cache_ov(
            key, model, traced, example_input_tuple, performance_hint,
            num_streams, clone_outputs, preprocess_config, stateful, precision,
            all_placeholder_names,
        )

    except Exception as e:
        logger.error(f"Compilation Failed: {e}")
        raise


# --- Import TorchDynamo Backend Submodule ---
from . import dynamo  # noqa: F401, E402



