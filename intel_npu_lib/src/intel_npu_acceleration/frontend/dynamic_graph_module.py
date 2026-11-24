"""Dynamic sequence-length bucketed graph wrapper for Intel NPU."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import torch

from intel_npu_acceleration.config import config as npu_config

if TYPE_CHECKING:
    from .graph_module import NPUGraphModule

class NPUDynamicGraphModule(torch.nn.Module):
    """Bucket-based dynamic sequence length wrapper."""

    def __init__(
        self,
        model: torch.nn.Module,
        example_input: Any,
        performance_hint: str | None = None,
        num_streams: int = 1,
        strict: bool = False,
        bucket_sizes: list[int] | None = None,
        dynamic_dim: int = 1,
        clone_outputs: bool = True,
        preprocess_config: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.model = model
        if performance_hint is None:
            from intel_npu_acceleration.device import get_performance_hint

            performance_hint = get_performance_hint()
        self.performance_hint = performance_hint
        self.num_streams = num_streams
        self.strict = strict
        self.dynamic_dim = dynamic_dim
        self.clone_outputs = clone_outputs
        self.preprocess_config = preprocess_config
        self.bucket_sizes = sorted(bucket_sizes) if bucket_sizes is not None else list(npu_config.default_bucket_sizes)
        if not self.bucket_sizes or any(size <= 0 for size in self.bucket_sizes):
            raise ValueError("bucket_sizes must contain positive sequence lengths")
        self._compiled_buckets: dict[int, NPUGraphModule] = {}
        self._bucket_lock = threading.RLock()
        args = (example_input,) if isinstance(example_input, torch.Tensor) else tuple(example_input)
        seq_len = self._get_seq_len(args)
        from .compiler import compile_to_npu

        if seq_len is not None:
            bucket = self._find_bucket(seq_len)
            padded = self._pad_inputs(args, seq_len, bucket)
            self.initial_compiled = compile_to_npu(
                self.model,
                padded,
                self.performance_hint,
                self.num_streams,
                self.strict,
                dynamic_buckets=False,
                clone_outputs=self.clone_outputs,
                preprocess_config=self.preprocess_config,
            )
            self._compiled_buckets[bucket] = self.initial_compiled
        else:
            self.initial_compiled = compile_to_npu(
                self.model,
                example_input,
                self.performance_hint,
                self.num_streams,
                self.strict,
                dynamic_buckets=False,
                clone_outputs=self.clone_outputs,
                preprocess_config=self.preprocess_config,
            )

    @property
    def compiled_model(self) -> Any:
        return self.initial_compiled.compiled_model

    @property
    def input_names(self) -> list[str]:
        return self.initial_compiled.input_names

    def _get_seq_len(self, args: tuple[Any, ...]) -> int | None:
        for arg in args:
            if isinstance(arg, torch.Tensor):
                dim = self.dynamic_dim
                if dim < 0:
                    dim += arg.dim()
                if not 0 <= dim < arg.dim():
                    raise ValueError(
                        f"dynamic_dim={self.dynamic_dim} is out of range for an input "
                        f"with {arg.dim()} dimensions"
                    )
                return int(arg.shape[dim])
        return None

    def _find_bucket(self, seq_len: int) -> int:
        import bisect
        import math

        idx = bisect.bisect_left(self.bucket_sizes, seq_len)
        if idx < len(self.bucket_sizes):
            return self.bucket_sizes[idx]
        return int(2 ** math.ceil(math.log2(seq_len)))

    def _pad_inputs(self, args: tuple[Any, ...], seq_len: int, bucket: int) -> tuple[Any, ...]:
        if seq_len == bucket:
            return args
        padded: list[Any] = []
        for arg in args:
            dim = self.dynamic_dim
            if isinstance(arg, torch.Tensor) and dim < 0:
                dim += arg.dim()
            if (
                isinstance(arg, torch.Tensor)
                and 0 <= dim < arg.dim()
                and arg.shape[dim] == seq_len
            ):
                pad_shape = list(arg.shape)
                pad_shape[dim] = bucket - seq_len
                pad_tensor = torch.zeros(pad_shape, dtype=arg.dtype, device=arg.device)
                padded.append(torch.cat([arg, pad_tensor], dim=dim))
            else:
                padded.append(arg)
        return tuple(padded)

    def _slice_outputs(self, outputs: Any, seq_len: int, bucket: int) -> Any:
        if seq_len == bucket:
            return outputs

        def _slice(t: Any) -> Any:
            dim = self.dynamic_dim
            if isinstance(t, torch.Tensor) and dim < 0:
                dim += t.dim()
            if (
                isinstance(t, torch.Tensor)
                and 0 <= dim < t.dim()
                and t.shape[dim] == bucket
            ):
                slices = [slice(None)] * t.dim()
                slices[dim] = slice(0, seq_len)
                return t[tuple(slices)]
            return t

        if isinstance(outputs, tuple):
            return tuple(_slice(t) for t in outputs)
        return _slice(outputs)

    def _get_or_compile_bucket(self, seq_len: int, args_tuple: tuple[Any, ...]) -> tuple[int, NPUGraphModule]:
        bucket = self._find_bucket(seq_len)
        with self._bucket_lock:
            if bucket not in self._compiled_buckets:
                padded = self._pad_inputs(args_tuple, seq_len, bucket)
                from .compiler import compile_to_npu

                self._compiled_buckets[bucket] = compile_to_npu(
                    self.model,
                    padded,
                    self.performance_hint,
                    self.num_streams,
                    self.strict,
                    dynamic_buckets=False,
                    clone_outputs=self.clone_outputs,
                    preprocess_config=self.preprocess_config,
                )
            return bucket, self._compiled_buckets[bucket]

    def forward(self, *args: Any) -> Any:
        args_tuple = tuple(args)
        seq_len = self._get_seq_len(args_tuple)
        if seq_len is not None:
            bucket, compiled = self._get_or_compile_bucket(seq_len, args_tuple)
            padded = self._pad_inputs(args_tuple, seq_len, bucket)
            return self._slice_outputs(compiled(*padded), seq_len, bucket)
        return self.initial_compiled(*args)

    def infer_async(self, *args: Any) -> tuple[Any, int, int | None, int | None]:
        args_tuple = tuple(args)
        seq_len = self._get_seq_len(args_tuple)
        if seq_len is not None:
            bucket, compiled = self._get_or_compile_bucket(seq_len, args_tuple)
            padded = self._pad_inputs(args_tuple, seq_len, bucket)
            return (compiled, compiled.infer_async(*padded), seq_len, bucket)
        return (self.initial_compiled, self.initial_compiled.infer_async(*args), None, None)

    def wait_async(self, handle: tuple[Any, int, int | None, int | None]) -> Any:
        compiled, req_idx, seq_len, bucket = handle
        outputs = compiled.wait_async(req_idx)
        if seq_len is not None and bucket is not None:
            return self._slice_outputs(outputs, seq_len, bucket)
        return outputs

    def reset_states(self) -> None:
        self.initial_compiled.reset_states()
        for compiled in self._compiled_buckets.values():
            compiled.reset_states()
