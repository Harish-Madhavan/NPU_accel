"""
NPU Graph Execution — compiled model wrapper with zero-copy and async support.

Optimized hot paths: static dtype maps, O(1) placeholder lookup, deduplicated
input/output binding.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any

import numpy as np
import openvino as ov
import torch

from intel_npu_acceleration.config import config as npu_config
from intel_npu_acceleration.utils import clean_name


def _clean_name(n: str) -> str:
    # Dynamo/JIT placeholder names (e.g. 'l_x') keep their leading prefix —
    # stripping it causes false cleaned-name collisions across arguments.
    return clean_name(n, strip_leading=False)

# ---------------------------------------------------------------------------
# Static dtype maps — avoid per-init torch.from_numpy allocations
# ---------------------------------------------------------------------------

_OV_TO_NP: dict[Any, Any] = {
    ov.Type.f32: np.float32,
    ov.Type.f16: np.float16,
    ov.Type.i32: np.int32,
    ov.Type.i64: np.int64,
    ov.Type.i8: np.int8,
    ov.Type.u8: np.uint8,
    ov.Type.boolean: bool,
}
_NP_TO_TORCH: dict[Any, torch.dtype] = {
    np.float32: torch.float32,
    np.float16: torch.float16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.int8: torch.int8,
    np.uint8: torch.uint8,
    bool: torch.bool,
}

# Also support ov.Type keys directly
_OV_TO_TORCH: dict[Any, torch.dtype] = {
    ov.Type.f32: torch.float32,
    ov.Type.f16: torch.float16,
    ov.Type.i32: torch.int32,
    ov.Type.i64: torch.int64,
    ov.Type.i8: torch.int8,
    ov.Type.u8: torch.uint8,
    ov.Type.boolean: torch.bool,
}


from .buffer_pool import LeasedBufferPool, NPUAsyncFuture


class NPUGraphModule(torch.nn.Module):
    """Wrapper around an OpenVINO compiled model with NPU-specific optimizations."""

    def __init__(
        self,
        compiled_model: Any,
        input_names: list[str],
        performance_hint: str = "LATENCY",
        num_streams: int = 1,
        clone_outputs: bool = True,
        all_placeholder_names: list[str] | None = None,
        folded_guards: list[tuple[int, Any, int]] | None = None,
        fallback_module: torch.nn.Module | None = None,
    ):
        super().__init__()
        self.compiled_model = compiled_model
        self.input_names = input_names
        self.performance_hint = performance_hint
        self.num_streams = num_streams
        self.clone_outputs = clone_outputs
        self._folded_guards = folded_guards or []
        self._fallback_module = fallback_module
        self.arg_indices = self._build_arg_indices(input_names, all_placeholder_names)
        self.cpu_device = torch.device("cpu")
        self.infer_requests = [self.compiled_model.create_infer_request() for _ in range(num_streams)]
        self.request_idx = 0
        self._lock = threading.Lock()
        self._request_condition = threading.Condition(self._lock)
        # Per-request locks: the global lock only protects round-robin index
        # assignment; each InferRequest has its own lock so multi-stream
        # forwards run truly in parallel instead of serializing on one lock.
        self._request_locks = [threading.Lock() for _ in range(num_streams)]
        self._request_busy = [False for _ in range(num_streams)]
        self._active_inputs: list[tuple[list[Any], list[torch.Tensor | None] | None] | None] = [
            None for _ in range(num_streams)
        ]
        self._init_io_metadata()

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_arg_indices(
        input_names: list[str], all_placeholder_names: list[str] | None
    ) -> list[int]:
        if all_placeholder_names is None:
            return list(range(len(input_names)))
        exact = {p.lower(): idx for idx, p in enumerate(all_placeholder_names)}
        # O(1) lookup instead of O(n) list.index scan.
        # Preserve first occurrence for duplicates.
        cleaned_first: dict[str, int] = {}
        for idx, p in enumerate(all_placeholder_names):
            k = _clean_name(p)
            if k not in cleaned_first:
                cleaned_first[k] = idx
        arg_indices: list[int] = []
        for name in input_names:
            low = name.lower()
            if low in exact:
                arg_indices.append(exact[low])
            else:
                cleaned = _clean_name(name)
                if cleaned in cleaned_first:
                    arg_indices.append(cleaned_first[cleaned])
                else:
                    arg_indices.append(len(arg_indices))
        return arg_indices

    def _init_io_metadata(self) -> None:
        self.target_dtypes: list[Any] = []
        self.target_torch_dtypes: list[torch.dtype] = []
        self.input_static: list[bool] = []
        self.input_sizes: list[int] = []
        for i in range(len(self.compiled_model.inputs)):
            ov_in = self.compiled_model.inputs[i]
            ov_type = ov_in.get_element_type()
            target_dtype = _OV_TO_NP.get(ov_type, np.float32)
            self.target_dtypes.append(target_dtype)
            self.target_torch_dtypes.append(_OV_TO_TORCH.get(ov_type, torch.float32))
            p_shape = ov_in.get_partial_shape()
            is_static = bool(p_shape.is_static)
            self.input_static.append(is_static)
            self.input_sizes.append(int(np.prod(list(p_shape.get_shape()))) if is_static else 0)

        self.input_tensors: list[list[ov.Tensor]] = [
            [req.get_input_tensor(i) for i in range(len(self.compiled_model.inputs))]
            for req in self.infer_requests
        ]
        self.input_torch_views: list[list[torch.Tensor | None]] = []
        for req_idx in range(self.num_streams):
            in_views: list[torch.Tensor | None] = []
            for i in range(len(self.compiled_model.inputs)):
                if self.input_static[i]:
                    try:
                        in_views.append(torch.from_numpy(self.input_tensors[req_idx][i].data))
                    except Exception:
                        in_views.append(None)
                else:
                    in_views.append(None)
            self.input_torch_views.append(in_views)

        self.output_info: list[tuple[bool, tuple[int, ...] | None, torch.dtype | None]] = []
        self.output_pools: list[LeasedBufferPool | None] = []
        # The NPU plugin materializes boolean outputs as u8 bytes at runtime
        # even when the model declares boolean: flag those outputs so the
        # collector restores torch.bool (0/1 values are preserved).
        self.output_is_bool: list[bool] = []
        for j in range(len(self.compiled_model.outputs)):
            ov_out = self.compiled_model.outputs[j]
            p_shape = ov_out.get_partial_shape()
            if p_shape.is_static:
                shape = tuple(p_shape.get_shape())
                ov_type = ov_out.get_element_type()
                target_dtype = _OV_TO_NP.get(ov_type, np.float32)
                torch_dtype = _OV_TO_TORCH.get(ov_type, torch.float32)
                self.output_info.append((True, shape, torch_dtype))
                self.output_is_bool.append(ov_type == ov.Type.boolean)
                num_elements = int(np.prod(shape))
                if num_elements > npu_config.leased_buffer_threshold_elements or not self.clone_outputs:
                    self.output_pools.append(LeasedBufferPool(shape, torch_dtype))
                else:
                    self.output_pools.append(None)
            else:
                self.output_info.append((False, None, None))
                self.output_pools.append(None)

        self.has_output_pools = any(p is not None for p in self.output_pools)
        self.num_outputs = len(self.output_info)
        # Cache per-request output tensor wrappers (static outputs only).
        # Dynamic outputs are looked up fresh per forward since their
        # descriptors can change shape between inferences.
        self.output_tensors: list[list[Any]] = [
            [req.get_output_tensor(j) for j in range(len(self.compiled_model.outputs))]
            for req in self.infer_requests
        ]
        self.output_torch_views: list[list[torch.Tensor | None]] = []
        for req_idx in range(self.num_streams):
            out_views: list[torch.Tensor | None] = []
            for j in range(len(self.compiled_model.outputs)):
                if self.output_info[j][0]:
                    try:
                        out_views.append(torch.from_numpy(self.output_tensors[req_idx][j].data))
                    except Exception:
                        out_views.append(None)
                else:
                    out_views.append(None)
            self.output_torch_views.append(out_views)

        self.input_meta = list(
            zip(
                self.arg_indices,
                self.target_dtypes,
                self.target_torch_dtypes,
                self.input_static,
                self.input_sizes, strict=False,
            )
        )
        self._last_output_buf_ids = [[-1] * len(self.compiled_model.outputs) for _ in range(self.num_streams)]
        num_inputs = len(self.compiled_model.inputs)
        self._last_bound_copy: list[list[tuple[weakref.ref[torch.Tensor], int] | None]] = [
            [None] * num_inputs for _ in range(self.num_streams)
        ]
        self._last_bound_shared: list[list[tuple[torch.Tensor, int, Any] | None]] = [
            [None] * num_inputs for _ in range(self.num_streams)
        ]
        self._fast_inputs: list[list[tuple[int, torch.Tensor, torch.dtype, tuple[int, ...]]] | None] = []
        copy_threshold = npu_config.copy_threshold_elements
        for req_idx in range(self.num_streams):
            can_fast = (
                all(self.input_static)
                and all(s < copy_threshold for s in self.input_sizes)
                and all(v is not None for v in self.input_torch_views[req_idx])
            )
            if can_fast:
                pairs = []
                for i in range(len(self.compiled_model.inputs)):
                    view = self.input_torch_views[req_idx][i]
                    assert view is not None
                    pairs.append((
                        self.arg_indices[i],
                        view,
                        self.target_torch_dtypes[i],
                        tuple(view.shape),
                    ))
                self._fast_inputs.append(pairs)
            else:
                self._fast_inputs.append(None)

    # ------------------------------------------------------------------
    # Hot-path helpers — deduplicated between sync and async
    # ------------------------------------------------------------------

    def _get_numpy_view(
        self, val: Any, target_dtype: Any, target_tdtype: torch.dtype
    ) -> tuple[np.ndarray, Any]:
        cpu_device = self.cpu_device
        if isinstance(val, torch.Tensor):
            if val.device == cpu_device and val.dtype == target_tdtype and val.is_contiguous():
                return val.detach().numpy(), val
            cpu_val = val.detach()
            if cpu_val.device != cpu_device:
                cpu_val = cpu_val.cpu()
            if cpu_val.dtype != target_tdtype:
                cpu_val = cpu_val.to(target_tdtype)
            if not cpu_val.is_contiguous():
                cpu_val = cpu_val.contiguous()
            return cpu_val.numpy(), cpu_val
        np_view = np.asarray(val)
        if np_view.dtype != target_dtype:
            np_view = np_view.astype(target_dtype, copy=False)
        if not np_view.flags["C_CONTIGUOUS"]:
            np_view = np.ascontiguousarray(np_view)
        return np_view, np_view

    def _reserve_request(self, wait: bool) -> tuple[int, Any]:
        with self._request_condition:
            while True:
                for offset in range(self.num_streams):
                    idx = (self.request_idx + offset) % self.num_streams
                    if not self._request_busy[idx]:
                        self._request_busy[idx] = True
                        self.request_idx = (idx + 1) % self.num_streams
                        return idx, self.infer_requests[idx]
                if not wait:
                    raise RuntimeError(
                        "All NPU inference streams are busy; wait for an outstanding "
                        "async handle before submitting another inference."
                    )
                self._request_condition.wait()

    def _release_request(self, idx: int) -> None:
        with self._request_condition:
            self._request_busy[idx] = False
            self._request_condition.notify()

    def _bind_inputs(
        self,
        infer_request: Any,
        idx: int,
        args: tuple[Any, ...],
        keep_alive_out: list[Any] | None = None,
    ) -> None:
        last_copy = self._last_bound_copy[idx]
        last_shared = self._last_bound_shared[idx]
        fast_inputs = self._fast_inputs[idx]
        if fast_inputs is not None and keep_alive_out is None:
            try:
                cpu_device = self.cpu_device
                for i, (arg_idx, target_view, target_dtype, target_shape) in enumerate(fast_inputs):
                    val = args[arg_idx]
                    prev_copy = last_copy[i]
                    if (
                        prev_copy is not None
                        and prev_copy[0]() is val
                        and not val.is_inference()
                        and prev_copy[1] == val._version
                    ):
                        continue
                    if (
                        val.dtype == target_dtype
                        and val.shape == target_shape
                        and val.device == cpu_device
                        and val.is_contiguous()
                    ):
                        target_view.copy_(val)
                        last_copy[i] = None if val.is_inference() else (weakref.ref(val), val._version)
                        last_shared[i] = None
                    else:
                        last_copy[i] = None
                        raise ValueError("Fallback to general binding")
                return
            except Exception:
                pass

        input_meta = self.input_meta
        input_tensors = self.input_tensors[idx]
        input_torch_views = self.input_torch_views[idx]
        copy_threshold = npu_config.copy_threshold_elements
        get_view = self._get_numpy_view
        cpu_device = self.cpu_device
        for i, (arg_idx, target_dtype, target_tdtype, is_static, target_size) in enumerate(input_meta):
            val = args[arg_idx]
            is_tensor = isinstance(val, torch.Tensor)
            if is_static and target_size < copy_threshold:
                last_shared[i] = None
                if is_tensor and not val.is_inference():
                    prev_copy = last_copy[i]
                    if (
                        prev_copy is not None
                        and prev_copy[0]() is val
                        and prev_copy[1] == val._version
                    ):
                        if keep_alive_out is not None:
                            keep_alive_out.append(val)
                        continue
                target_view = input_torch_views[i]
                if (
                    target_view is not None
                    and is_tensor
                    and val.device == cpu_device
                    and val.dtype == target_tdtype
                    and val.shape == target_view.shape
                    and val.is_contiguous()
                ):
                    target_view.copy_(val)
                    last_copy[i] = None if val.is_inference() else (weakref.ref(val), val._version)
                    if keep_alive_out is not None:
                        keep_alive_out.append(val)
                    continue

                last_copy[i] = None
                np_view, keep_obj = get_view(val, target_dtype, target_tdtype)
                if keep_alive_out is not None:
                    keep_alive_out.append(keep_obj)
                ov_tensor = input_tensors[i]
                if np_view.shape != ov_tensor.shape:
                    if np_view.ndim == 0 and len(ov_tensor.shape) == 1:
                        np_view = np_view.reshape(1)
                    elif np_view.ndim == 1 and np_view.shape[0] == 1 and len(ov_tensor.shape) == 0:
                        np_view = np_view.reshape(())
                np.copyto(ov_tensor.data, np_view)
            else:
                last_copy[i] = None
                if is_tensor and not val.is_inference():
                    prev_shared = last_shared[i]
                    if (
                        prev_shared is not None
                        and prev_shared[0] is val
                        and prev_shared[1] == val._version
                    ):
                        if keep_alive_out is not None:
                            keep_alive_out.append(val)
                        continue
                np_view, keep_obj = get_view(val, target_dtype, target_tdtype)
                if keep_alive_out is not None:
                    keep_alive_out.append(keep_obj)
                try:
                    ov_tensor = ov.Tensor(np_view, shared_memory=True)
                    infer_request.set_input_tensor(i, ov_tensor)
                except RuntimeError:
                    expected_shape = list(self.compiled_model.inputs[i].get_partial_shape().get_shape())
                    if np_view.ndim == 0 and expected_shape == [1]:
                        np_view = np_view.reshape(1)
                    elif np_view.ndim == 1 and np_view.shape[0] == 1 and expected_shape == []:
                        np_view = np_view.reshape(())
                    ov_tensor = ov.Tensor(np_view, shared_memory=True)
                    infer_request.set_input_tensor(i, ov_tensor)
                if is_tensor and keep_obj is val and not val.is_inference():
                    last_shared[i] = (val, val._version, ov_tensor)
                else:
                    last_shared[i] = None

    def _lease_outputs(self, infer_request: Any, idx: int = 0) -> list[torch.Tensor | None] | None:
        if not self.has_output_pools:
            return None
        leased: list[torch.Tensor | None] = []
        last_ids = self._last_output_buf_ids[idx]
        for j, pool in enumerate(self.output_pools):
            if pool is not None:
                buf = pool.lease()
                leased.append(buf)
                buf_id = id(buf)
                if last_ids[j] != buf_id:
                    infer_request.set_output_tensor(j, pool.get_ov_tensor(buf))
                    last_ids[j] = buf_id
            else:
                leased.append(None)
        return leased

    def _extract_unleased_output(
        self,
        j: int,
        infer_request: Any,
        output_torch_views: list[torch.Tensor | None] | None,
        output_tensors: list[Any],
        clone_outputs: bool,
    ) -> torch.Tensor:
        if (
            self.output_info[j][0]
            and output_torch_views is not None
            and j < len(output_torch_views)
            and output_torch_views[j] is not None
        ):
            t = output_torch_views[j]
        elif self.output_info[j][0] and j < len(output_tensors):
            t = torch.from_numpy(output_tensors[j].data)
        else:
            t = torch.from_numpy(infer_request.get_output_tensor(j).data)
        if j < len(self.output_is_bool) and self.output_is_bool[j]:
            t = t.to(torch.bool)
        return t.clone() if clone_outputs else t

    def _collect_outputs(
        self, infer_request: Any, leased_bufs: list[torch.Tensor | None] | None,
        request_idx: int = 0,
    ) -> list[torch.Tensor]:
        clone_outputs = self.clone_outputs
        output_pools = self.output_pools
        output_info = self.output_info
        output_torch_views = self.output_torch_views[request_idx] if request_idx < len(self.output_torch_views) else None
        output_tensors = self.output_tensors[request_idx] if request_idx < len(self.output_tensors) else []

        # Single-output fast paths
        if self.num_outputs == 1 and not self.output_is_bool[0]:
            if leased_bufs is not None and leased_bufs[0] is not None:
                buf = leased_bufs[0]
                pool = output_pools[0]
                assert pool is not None
                if clone_outputs:
                    out = buf.clone()
                    pool.release(id(buf), buf)
                    return [out]
                view = buf.detach()
                weakref.finalize(view, pool.release, id(buf), buf)
                return [view]
            if leased_bufs is None and output_info[0][0] and output_torch_views is not None and output_torch_views[0] is not None:
                t = output_torch_views[0]
                return [t.clone() if clone_outputs else t]

        outputs: list[torch.Tensor] = []
        for j in range(self.num_outputs):
            buf = leased_bufs[j] if leased_bufs is not None else None
            if buf is not None:
                pool = output_pools[j]
                assert pool is not None
                if clone_outputs:
                    outputs.append(buf.clone())
                    pool.release(id(buf), buf)
                else:
                    view = buf.detach()
                    weakref.finalize(view, pool.release, id(buf), buf)
                    outputs.append(view)
            else:
                outputs.append(
                    self._extract_unleased_output(j, infer_request, output_torch_views, output_tensors, clone_outputs)
                )
        return outputs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forward(self, *args: Any) -> Any:
        if self._folded_guards:
            for g_idx, g_ref, g_ver in self._folded_guards:
                val = args[g_idx]
                if g_ref() is not val or val.is_inference() or val._version != g_ver:
                    if self._fallback_module is not None:
                        return self._fallback_module(*args)
                    raise RuntimeError("Folded parameter mutated in-place without fallback module.")
        if self.num_streams == 1:
            req = self.infer_requests[0]
            with self._request_locks[0]:
                if not self._request_busy[0]:
                    leased = None
                    try:
                        self._bind_inputs(req, 0, args)
                        leased = self._lease_outputs(req, 0)
                        req.infer()
                        outputs = self._collect_outputs(req, leased, 0)
                        return outputs[0] if len(outputs) == 1 else tuple(outputs)
                    except Exception:
                        if leased is not None:
                            for j, buf in enumerate(leased):
                                pool = self.output_pools[j]
                                if buf is not None and pool is not None:
                                    pool.release(id(buf), buf)
                        raise
        idx, req = self._reserve_request(wait=True)
        with self._request_locks[idx]:
            leased = None
            try:
                self._bind_inputs(req, idx, args)
                leased = self._lease_outputs(req, idx)
                req.infer()
                outputs = self._collect_outputs(req, leased, idx)
                return outputs[0] if len(outputs) == 1 else tuple(outputs)
            except Exception:
                if leased is not None:
                    for j, buf in enumerate(leased):
                        pool = self.output_pools[j]
                        if buf is not None and pool is not None:
                            pool.release(id(buf), buf)
                raise
            finally:
                self._release_request(idx)

    def infer_direct(self, *args: Any) -> Any:
        """Fast-path direct execution for high-frequency loops (e.g. SLM decoding).

        Bypasses output leasing pool management, weakref finalizers, and thread locks.
        Directly writes inputs into hardware input views, calls `infer()`, and returns
        the pre-bound underlying output tensor view.
        """
        req = self.infer_requests[0]
        self._bind_inputs(req, 0, args)
        req.infer()
        if self.output_torch_views and self.output_torch_views[0] and self.output_torch_views[0][0] is not None:
            out_views = self.output_torch_views[0]
            return out_views[0] if self.num_outputs == 1 else out_views
        return self.forward(*args)

    def infer_direct_async(self, *args: Any) -> None:
        """Asynchronously dispatch execution on stream 0 directly without lock contention."""
        req = self.infer_requests[0]
        self._bind_inputs(req, 0, args)
        req.start_async()

    def wait_direct(self) -> Any:
        """Wait for stream 0 direct execution and return pre-bound output view."""
        req = self.infer_requests[0]
        req.wait()
        if self.output_torch_views and self.output_torch_views[0] and self.output_torch_views[0][0] is not None:
            out_views = self.output_torch_views[0]
            return out_views[0] if self.num_outputs == 1 else out_views
        return self._collect_outputs(req, None, 0)

    def infer_async(self, *args: Any) -> int:
        """Start an asynchronous inference request. Returns request index handle."""
        idx, req = self._reserve_request(wait=False)
        with self._request_locks[idx]:
            keep_alive: list[Any] = []
            leased = None
            try:
                self._bind_inputs(req, idx, args, keep_alive_out=keep_alive)
                leased = self._lease_outputs(req, idx)
                self._active_inputs[idx] = (keep_alive, leased)
                req.start_async()
            except Exception:
                self._active_inputs[idx] = None
                if leased is not None:
                    for j, buf in enumerate(leased):
                        pool = self.output_pools[j]
                        if buf is not None and pool is not None:
                            pool.release(id(buf), buf)
                self._release_request(idx)
                raise
            return idx

    def wait_async(self, handle: int) -> Any:
        if not 0 <= handle < self.num_streams:
            raise ValueError(f"Invalid async inference handle: {handle}")
        req = self.infer_requests[handle]
        with self._request_locks[handle]:
            if not self._request_busy[handle]:
                raise RuntimeError(f"Async inference handle {handle} is not active.")
            active = self._active_inputs[handle]
            leased = active[1] if active is not None else None
            try:
                req.wait()
                outputs = self._collect_outputs(req, leased, handle)
                return outputs[0] if len(outputs) == 1 else tuple(outputs)
            except Exception:
                if leased is not None:
                    for j, buf in enumerate(leased):
                        pool = self.output_pools[j]
                        if buf is not None and pool is not None:
                            pool.release(id(buf), buf)
                raise
            finally:
                self._active_inputs[handle] = None
                self._release_request(handle)

    def submit(self, *args: Any) -> NPUAsyncFuture:
        return NPUAsyncFuture(self, self.infer_async(*args))

    def batch_infer(self, inputs_list: list[tuple[Any, ...]]) -> list[Any]:
        """Pipelined batch inference across all streams."""
        if not inputs_list:
            return []
        results: list[Any] = [None] * len(inputs_list)
        active: list[tuple[int, NPUAsyncFuture]] = []
        for i, entry in enumerate(inputs_list):
            args = entry if isinstance(entry, tuple) else (entry,)
            while len(active) >= self.num_streams:
                idx, fut = active.pop(0)
                results[idx] = fut.result()
            active.append((i, self.submit(*args)))
        for idx, fut in active:
            results[idx] = fut.result()
        return results

    def reset_states(self) -> None:
        for req in self.infer_requests:
            for state in req.query_state():
                state.reset()

    def get_profiling_info(self, request_idx: int = 0) -> list[Any]:
        if 0 <= request_idx < len(self.infer_requests):
            try:
                return self.infer_requests[request_idx].get_profiling_info()
            except Exception as e:
                return [{"error": str(e)}]
        return []



from .dynamic_graph_module import NPUDynamicGraphModule

__all__ = [
    "LeasedBufferPool",
    "NPUAsyncFuture",
    "NPUDynamicGraphModule",
    "NPUGraphModule",
]
