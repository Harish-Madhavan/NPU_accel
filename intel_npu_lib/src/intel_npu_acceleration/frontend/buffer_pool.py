"""Async future and weakref-backed leased buffer pool for NPU graph execution."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import openvino as ov
import torch

if TYPE_CHECKING:
    from .graph_module import NPUGraphModule

class NPUAsyncFuture:
    """Future handle for asynchronous NPU execution."""

    def __init__(self, module: NPUGraphModule, handle: int):
        self._module = module
        self._handle = handle
        self._result: Any = None
        self._completed = False

    def wait(self) -> None:
        if not self._completed:
            self._result = self._module.wait_async(self._handle)
            self._completed = True

    def result(self) -> Any:
        self.wait()
        return self._result

    def is_ready(self) -> bool:
        """Non-blocking poll — never consumes output buffers."""
        if self._completed:
            return True
        req = self._module.infer_requests[self._handle]
        if hasattr(req, "wait_for"):
            try:
                return bool(req.wait_for(0))
            except Exception:
                pass
        return self._completed


class LeasedBufferPool:
    """Pool of pre-allocated tensors with weakref-based auto-return."""

    __slots__ = ("_active", "_cached_ov_tensors", "_lock", "dtype", "idle_buffers", "shape")

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
        self.shape = shape
        self.dtype = dtype
        self.idle_buffers: list[torch.Tensor] = []
        self._active: set[int] = set()
        self._cached_ov_tensors: dict[int, ov.Tensor] = {}
        self._lock = threading.Lock()

    @property
    def active_buffers(self) -> set[int]:
        return self._active

    @active_buffers.setter
    def active_buffers(self, value: set[int]) -> None:
        self._active = value

    def lease(self) -> torch.Tensor:
        with self._lock:
            buf = self.idle_buffers.pop() if self.idle_buffers else torch.empty(self.shape, dtype=self.dtype)
            self._active.add(id(buf))
            return buf

    _MAX_IDLE_BUFFERS = 64

    def get_ov_tensor(self, buf: torch.Tensor) -> ov.Tensor:
        buf_id = id(buf)
        with self._lock:
            ov_t = self._cached_ov_tensors.get(buf_id)
            if ov_t is None:
                ov_t = ov.Tensor(buf.numpy(), shared_memory=True)
                self._cached_ov_tensors[buf_id] = ov_t
            return ov_t

    def release(self, buf_id: int, buf: torch.Tensor) -> None:
        with self._lock:
            if buf_id in self._active:
                self._active.remove(buf_id)
                if len(self.idle_buffers) < self._MAX_IDLE_BUFFERS:
                    self.idle_buffers.append(buf)
                else:
                    self._cached_ov_tensors.pop(buf_id, None)


