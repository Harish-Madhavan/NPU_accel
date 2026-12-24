"""
Quantized Neural Network Layers and Utilities for Intel NPU.
"""

import torch
import torch.nn as nn


def _quantize_symmetric(
    w: torch.Tensor, mode: str, granularity: str, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight tensor symmetrically to INT8 or INT4_SYM (stored as int8)."""
    q_max = 127.0 if mode == "int8" else 7.0
    q_low = -128 if mode == "int8" else -8
    q_high = 127 if mode == "int8" else 7
    c_out, c_in = w.shape
    if granularity == "per-group":
        w_target = w.reshape(c_out, c_in // group_size, group_size)
        scale = w_target.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / q_max
        quantized_w = (w_target / scale).round().clamp(q_low, q_high).to(torch.int8).reshape(c_out, c_in)
    elif granularity == "per-channel":
        scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / q_max
        quantized_w = (w / scale).round().clamp(q_low, q_high).to(torch.int8)
    else:
        scale = w.abs().max().clamp(min=1e-6) / q_max
        quantized_w = (w / scale).round().clamp(q_low, q_high).to(torch.int8)
    return quantized_w, scale


def _quantize_asymmetric_int4(
    w: torch.Tensor, granularity: str, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a weight tensor asymmetrically to packed uint8 INT4 (2 nibbles/byte)."""
    c_out, c_in = w.shape
    if c_in % 2 != 0:
        raise ValueError(f"INT4 packing requires in_features to be even, got {c_in}")
    if granularity == "per-group":
        w_target = w.reshape(c_out, c_in // group_size, group_size)
        w_min = w_target.amin(dim=-1, keepdim=True).clamp(max=0.0)
        w_max = w_target.amax(dim=-1, keepdim=True).clamp(min=0.0)
    elif granularity == "per-channel":
        w_target = w
        w_min = w.amin(dim=-1, keepdim=True).clamp(max=0.0)
        w_max = w.amax(dim=-1, keepdim=True).clamp(min=0.0)
    else:
        w_target = w
        w_min = w.min().clamp(max=0.0)
        w_max = w.max().clamp(min=0.0)

    scale = (w_max - w_min).clamp(min=1e-6) / 15.0
    zero_point = (-w_min / scale).round().clamp(0, 15).to(torch.int8)
    q_w = (w_target / scale + zero_point.to(w.dtype)).round().clamp(0, 15).to(torch.uint8)
    if granularity == "per-group":
        q_w = q_w.reshape(c_out, c_in)

    packed = q_w[:, 0::2] + q_w[:, 1::2] * 16
    return packed, scale, zero_point


def quantize(
    model: nn.Module,
    mode: str = "int8",
    granularity: str = "per-channel",
    group_size: int = 128,
) -> nn.Module:
    """
    Quantize all `torch.nn.Linear` layers in the model for Intel NPU acceleration.

    Supports:
      - mode="int8": 8-bit symmetric quantization (per-channel, per-tensor, or per-group).
      - mode="int4": 4-bit asymmetric quantization packed as 2 nibbles per uint8 byte.
      - mode="int4_sym": 4-bit symmetric quantization ([-8, 7]) for native NPU i4 QDQ.
      - granularity: "per-channel" (default), "per-tensor", or "per-group".

    Args:
        model (nn.Module): Model containing Linear layers to quantize.
        mode (str, optional): Target precision ('int8', 'int4', or 'int4_sym'). Defaults to 'int8'.
        granularity (str, optional): Scale granularity ('per-channel', 'per-tensor', or 'per-group'). Defaults to 'per-channel'.
        group_size (int, optional): Group size when granularity='per-group'. Defaults to 128.

    Returns:
        nn.Module: Model with quantized weights updated in-place.
    """
    if mode not in ["int8", "int4", "int4_sym"]:
        raise ValueError(f"Unsupported quantization mode: '{mode}'. Expected 'int8', 'int4', or 'int4_sym'.")
    if granularity not in ["per-channel", "per-tensor", "per-group"]:
        raise ValueError(f"Unsupported granularity: '{granularity}'. Expected 'per-channel', 'per-tensor', or 'per-group'.")
    if granularity == "per-group" and group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    from .modules import Linear as NPULinear

    with torch.no_grad():
        for _name, module in model.named_modules():
            if isinstance(module, (nn.Linear, NPULinear)):
                w = module.weight.data
                _, c_in = w.shape
                eff_gran = "per-channel" if (granularity == "per-group" and c_in % group_size != 0) else granularity
                if eff_gran == "per-group":
                    module.weight_group_size = group_size

                if mode in ("int8", "int4_sym"):
                    quantized_w, scale = _quantize_symmetric(w, mode, eff_gran, group_size)
                    module.weight.requires_grad = False
                    module.weight.data = quantized_w
                    module.register_buffer("weight_scale", scale)
                    module.quantization_mode = mode
                    module.quantization_granularity = eff_gran

                elif mode == "int4":
                    packed, scale, zero_point = _quantize_asymmetric_int4(w, eff_gran, group_size)
                    module.weight.requires_grad = False
                    module.weight.data = packed
                    module.register_buffer("weight_scale", scale)
                    module.register_buffer("weight_zero_point", zero_point)
                    module.quantization_mode = "int4"
                    module.quantization_granularity = eff_gran

    return model

