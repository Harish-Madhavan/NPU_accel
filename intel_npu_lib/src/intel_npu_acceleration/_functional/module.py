import math
import warnings
from typing import List, Optional

import torch

from .utils import (
    _C,
    _MISS,
    _is_proxy,
    _or_empty,
    _promote_binary,
    _reduction_code,
    _restore_dtype,
    _to_pair,
    _try_npu,
    unpack_int4_packed,
)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _C is None or _is_proxy(a, b):
        return torch.matmul(a, b)
    a, b, orig = _promote_binary(a, b)
    return _restore_dtype(_C.npu_matmul(a, b), orig)


def linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        _C is None
        or _is_proxy(input, weight, bias)
    ):
        return torch.nn.functional.linear(input, weight, bias)
    # C++ extension expects a bias tensor; pass an empty one if None
    return _C.npu_linear(input, weight, _or_empty(bias, input.dtype))


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if _C is None or _is_proxy(input, weight):
        # Pure-PyTorch fallback
        rms = torch.sqrt(input.float().pow(2).mean(-1, keepdim=True) + eps)
        return ((input.float() / rms) * weight.float()).to(input.dtype)
    return _C.npu_rmsnorm(input, weight, eps)


def layer_norm(
    input: torch.Tensor,
    normalized_shape: list[int],
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if _C is None or _is_proxy(input, weight, bias):
        return torch.nn.functional.layer_norm(
            input, normalized_shape, weight, bias, eps
        )
    return _C.npu_layer_norm(
        input,
        list(normalized_shape),
        _or_empty(weight, input.dtype),
        _or_empty(bias, input.dtype),
        eps,
    )


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float = 0.0,
) -> torch.Tensor:
    if _C is None or _is_proxy(query, key, value, attn_mask):
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=None if scale <= 0 else scale,
        )
    return _C.npu_scaled_dot_product_attention(
        query, key, value, _or_empty(attn_mask, query.dtype), dropout_p, is_causal, scale
    )


def update_kv_cache(
    cache: torch.Tensor,
    new_kv: torch.Tensor,
    position: int,
) -> torch.Tensor:
    if (
        _C is None
        or _is_proxy(cache, new_kv, position)
    ):
        seq_len = new_kv.shape[1]
        if isinstance(position, (int, float)):
            indices = torch.arange(position, position + seq_len, dtype=torch.long)
        elif isinstance(position, torch.Tensor) and not isinstance(
            position, torch.fx.Proxy
        ) and not torch.jit.is_tracing():
            indices = torch.arange(
                position.item(), position.item() + seq_len, dtype=torch.long
            )
        else:
            indices = (
                torch.arange(seq_len, dtype=torch.long, device=new_kv.device) + position
            )
        return cache.index_copy(1, indices, new_kv)

    if isinstance(position, int):
        pos_tensor = torch.tensor(position, dtype=torch.long, device=cache.device)
    else:
        if isinstance(position, torch.Tensor) and position.dim() > 0:
            pos_tensor = position.squeeze()
        else:
            pos_tensor = position

    return _C.npu_update_kv_cache(cache, new_kv, pos_tensor)


def quantized_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if any(isinstance(arg, torch.fx.Proxy) for arg in (input, weight, scale, zero_point, bias)):
        out_features = weight.shape[0]
        out_shape = input.shape[:-1] + (out_features,)
        return torch.empty(out_shape, dtype=input.dtype, device=input.device)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)

        is_int4 = (
            weight.dtype == torch.uint8
            and len(weight.shape) == 2
            and weight.shape[1] == input.shape[-1] // 2
        )

        if _C is None or _is_proxy(input, weight, scale, zero_point, bias):
            if is_int4:
                w_float = unpack_int4_packed(weight)
            else:
                w_float = weight.float()

            if zero_point is not None and zero_point.numel() > 0:
                w_float = w_float - zero_point.float()
            w_float = w_float * scale.float()
            w_float = w_float.to(input.dtype)
            return torch.nn.functional.linear(input, w_float, bias)

    return _C.npu_quantized_linear(
        input,
        weight,
        scale,
        _or_empty(zero_point, input.dtype, input.device),
        _or_empty(bias, input.dtype, input.device),
    )


def rotary_embedding(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Hardware accelerated Rotary Position Embedding (RoPE) for LLMs."""
    res = _try_npu("npu_rotary_embedding", x, cos, sin)
    if res is not _MISS:
        return res
    # PyTorch CPU reference fallback
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)


def conv2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    groups: int = 1,
) -> torch.Tensor:
    if _C is None or isinstance(input, torch.fx.Proxy):
        return torch.nn.functional.conv2d(
            input,
            weight,
            bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )

    return _C.npu_conv2d(
        input,
        weight,
        _or_empty(bias, input.dtype),
        _to_pair(stride),
        _to_pair(padding),
        _to_pair(dilation),
        groups,
    )


def max_pool2d(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode: bool = False,
) -> torch.Tensor:
    if _C is None or _is_proxy(input):
        return torch.nn.functional.max_pool2d(
            input,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            ceil_mode=ceil_mode,
        )

    k_pair = _to_pair(kernel_size)
    s_pair = k_pair if stride is None else _to_pair(stride)
    return _C.npu_max_pool2d(
        input,
        k_pair,
        s_pair,
        _to_pair(padding),
        _to_pair(dilation),
        ceil_mode,
    )


def conv2d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    stride=(1, 1),
    padding=(0, 0),
    dilation=(1, 1),
    groups: int = 1,
    needs_input_grad: bool = True,
    needs_weight_grad: bool = True,
    needs_bias_grad: bool = True,
) -> tuple:
    """Conv2d gradients via Level Zero kernels (transposed conv, im2col+MatMul, ReduceSum)."""
    res = _try_npu(
        "npu_conv2d_backward",
        grad_output,
        input,
        weight,
        _to_pair(stride),
        _to_pair(padding),
        _to_pair(dilation),
        groups,
        needs_input_grad,
        needs_weight_grad,
        needs_bias_grad,
    )
    if res is not _MISS:
        grad_input, grad_weight, grad_bias = res
        return (
            grad_input if needs_input_grad else None,
            grad_weight if needs_weight_grad else None,
            grad_bias if needs_bias_grad else None,
        )
    grad_input = grad_weight = grad_bias = None
    if needs_input_grad:
        grad_input = torch.nn.grad.conv2d_input(
            input.shape, weight, grad_output,
            stride=stride, padding=padding, dilation=dilation, groups=groups,
        )
    if needs_weight_grad:
        grad_weight = torch.nn.grad.conv2d_weight(
            input, weight.shape, grad_output,
            stride=stride, padding=padding, dilation=dilation, groups=groups,
        )
    if needs_bias_grad:
        grad_bias = grad_output.sum(dim=(0, 2, 3))
    return grad_input, grad_weight, grad_bias


def scaled_dot_product_attention_backward(
    grad_output: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float = 0.0,
) -> tuple:
    """SDPA gradients via the Level Zero recompute-and-chain-rule kernel."""
    res = _try_npu(
        "npu_scaled_dot_product_attention_backward",
        grad_output,
        query,
        key,
        value,
        _or_empty(attn_mask, query.dtype),
        dropout_p,
        is_causal,
        scale,
    )
    if res is not _MISS:
        return tuple(res)
    with torch.enable_grad():
        q = query.detach().requires_grad_(True)
        k = key.detach().requires_grad_(True)
        v = value.detach().requires_grad_(True)
        out_cpu = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
            scale=scale if scale else None,
        )
        out_cpu.backward(grad_output)
        return q.grad, k.grad, v.grad


def embedding(weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if _C is None or _is_proxy(weight, indices):
        return torch.nn.functional.embedding(indices, weight)
    return _C.npu_embedding(weight, indices)


def embedding_backward(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_embeddings: int,
    padding_idx: int | None = None,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> torch.Tensor:
    """Scatter gradients into the embedding table on the NPU (one-hot + MatMul kernel)."""
    if padding_idx is None and not scale_grad_by_freq and not sparse:
        res = _try_npu("npu_embedding_backward", grad_output, indices, num_embeddings)
        if res is not _MISS:
            return res
    if padding_idx is None:
        padding_idx = -1
    return torch.ops.aten.embedding_backward(
        grad_output, indices, num_embeddings, padding_idx, scale_grad_by_freq, sparse
    )


def mse_loss(pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    if _C is None or _is_proxy(pred, target):
        return torch.nn.functional.mse_loss(pred, target, reduction=reduction)
    return _C.npu_mse_loss(pred, target, _reduction_code(reduction))


def mse_loss_backward(
    grad_output: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Gradient of MSE loss: 2 * (pred - target) [* 1/N for mean] scaled by grad_output."""
    res = _try_npu("npu_mse_loss_backward", grad_output, pred, target, _reduction_code(reduction))
    if res is not _MISS:
        return res
    scale = 2.0 / pred.numel() if reduction == "mean" else 2.0
    return grad_output * scale * (pred - target)


def cross_entropy_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    res = _try_npu("npu_cross_entropy_loss", pred, target, _reduction_code(reduction))
    if res is not _MISS:
        return res
    return torch.nn.functional.cross_entropy(pred, target, reduction=reduction)


def cross_entropy_loss_backward(
    grad_output: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    res = _try_npu(
        "npu_cross_entropy_loss_backward", grad_output, pred, target, _reduction_code(reduction)
    )
    if res is not _MISS:
        return res
    sm = torch.softmax(pred, dim=-1)
    if target.dim() == pred.dim():
        target_prob = target
        grad = sm - target_prob
        valid_count = max(target.numel() // max(pred.shape[-1], 1), 1)
    else:
        valid = target != -100
        safe_target = target.clamp(min=0)
        target_prob = torch.zeros_like(pred).scatter_(
            -1, safe_target.unsqueeze(-1), valid.unsqueeze(-1).to(pred.dtype)
        )
        grad = (sm - target_prob) * valid.unsqueeze(-1).to(pred.dtype)
        valid_count = max(int(valid.sum().item()), 1)
    if reduction == "mean":
        grad = grad / valid_count
    if reduction == "none" and grad_output.dim() < grad.dim():
        grad_output = grad_output.unsqueeze(-1)
    return grad * grad_output


def l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute L1 loss (Mean Absolute Error) accelerated on Intel NPU."""
    res = _try_npu("npu_l1_loss", pred, target, _reduction_code(reduction))
    if res is not _MISS:
        return res
    return torch.nn.functional.l1_loss(pred, target, reduction=reduction)


def l1_loss_backward(
    grad_output: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute backward gradient for L1 loss."""
    res = _try_npu("npu_l1_loss_backward", grad_output, pred, target, _reduction_code(reduction))
    if res is not _MISS:
        return res
    diff = pred - target
    sgn = torch.sign(diff)
    if reduction == "mean":
        sgn = sgn / pred.numel()
    return sgn * grad_output


def bce_with_logits_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute Binary Cross Entropy with Logits Loss."""
    return torch.nn.functional.binary_cross_entropy_with_logits(
        input, target, weight=weight, reduction=reduction, pos_weight=pos_weight
    )


def bce_with_logits_loss_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute backward gradient for Binary Cross Entropy with Logits Loss."""
    sig = torch.sigmoid(input)
    if pos_weight is not None:
        grad = sig * (1.0 + (pos_weight - 1.0) * target) - target * pos_weight
    else:
        grad = sig - target
    if weight is not None:
        grad = grad * weight
    if reduction == "mean":
        grad = grad / input.numel()
    return grad * grad_output



def matmul_backward(grad_output: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> list[torch.Tensor]:
    res = _try_npu("npu_matmul_backward", grad_output, a, b)
    if res is not _MISS:
        return res
    grad_a = grad_output @ b.transpose(-2, -1)
    grad_b = a.transpose(-2, -1) @ grad_output
    return [grad_a, grad_b]


def linear_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    needs_input_grad: bool = True,
    needs_weight_grad: bool = True,
    needs_bias_grad: bool = True,
) -> list[torch.Tensor]:
    res = _try_npu(
        "npu_linear_backward",
        grad_output,
        input,
        weight,
        needs_input_grad,
        needs_weight_grad,
        needs_bias_grad,
    )
    if res is not _MISS:
        return res
    grad_input = grad_output @ weight if needs_input_grad else torch.empty(0)
    grad_weight = grad_output.reshape(-1, grad_output.size(-1)).t() @ input.reshape(-1, input.size(-1)) if needs_weight_grad else torch.empty(0)
    grad_bias = grad_output.reshape(-1, grad_output.size(-1)).sum(0) if needs_bias_grad else torch.empty(0)
    return [grad_input, grad_weight, grad_bias]


def relu_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_relu_backward", grad_output, input)
    if res is not _MISS:
        return res
    grad = grad_output.clone()
    grad[input <= 0] = 0
    return grad


def gelu_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_gelu_backward", grad_output, input)
    if res is not _MISS:
        return res
    # Exact GELU derivative fallback
    c1 = 1.0 / math.sqrt(2.0)
    c2 = 1.0 / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(c1 * input))
    pdf = c2 * torch.exp(-0.5 * input.pow(2))
    return grad_output * (cdf + input * pdf)


def silu_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_silu_backward", grad_output, input)
    if res is not _MISS:
        return res
    s = torch.sigmoid(input)
    return grad_output * (s * (1.0 + input * (1.0 - s)))


def softmax_backward(grad_output: torch.Tensor, output: torch.Tensor, dim: int = -1) -> torch.Tensor:
    res = _try_npu("npu_softmax_backward", grad_output, output, dim)
    if res is not _MISS:
        return res
    sum_gy = (grad_output * output).sum(dim=dim, keepdim=True)
    return output * (grad_output - sum_gy)


def sin_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_sin_backward", grad_output, input)
    if res is not _MISS:
        return res
    return grad_output * torch.cos(input)


def cos_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_cos_backward", grad_output, input)
    if res is not _MISS:
        return res
    return -grad_output * torch.sin(input)


def exp_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_exp_backward", grad_output, input)
    if res is not _MISS:
        return res
    return grad_output * torch.exp(input)


def sqrt_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_sqrt_backward", grad_output, input)
    if res is not _MISS:
        return res
    return grad_output * 0.5 / torch.sqrt(input)


def abs_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_abs_backward", grad_output, input)
    if res is not _MISS:
        return res
    return grad_output * torch.sign(input)


def rsqrt_backward(grad_output: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    res = _try_npu("npu_rsqrt_backward", grad_output, input)
    if res is not _MISS:
        return res
    return grad_output * -0.5 * torch.pow(input, -1.5)


def pow_backward(
    grad_output: torch.Tensor,
    a: torch.Tensor,
    exponent: torch.Tensor,
    needs_a_grad: bool = True,
    needs_exponent_grad: bool = False,
) -> tuple:
    """Gradient w.r.t. the base on NPU; exponent gradients use the CPU fallback."""
    if not needs_exponent_grad:
        res = _try_npu("npu_pow_backward", grad_output, a, exponent)
        if res is not _MISS:
            return res, None
    grad_a = exponent * torch.pow(a, exponent - 1) * grad_output
    grad_exp = None
    if needs_exponent_grad:
        grad_exp = (torch.pow(a, exponent) * torch.log(a) * grad_output).sum_to_size(exponent.shape)
    return grad_a, grad_exp


def clamp_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    min_val: float,
    max_val: float,
) -> torch.Tensor:
    res = _try_npu("npu_clamp_backward", grad_output, input, min_val, max_val)
    if res is not _MISS:
        return res
    mask = (input >= min_val) & (input <= max_val)
    return grad_output * mask.to(grad_output.dtype)


def where_backward(grad_output: torch.Tensor, condition: torch.Tensor) -> tuple:
    res = _try_npu("npu_where_backward", grad_output, condition)
    if res is not _MISS:
        return tuple(res)
    mask = condition.to(grad_output.dtype)
    return grad_output * mask, grad_output * (1.0 - mask)


def triu_backward(grad_output: torch.Tensor, diagonal: int = 0) -> torch.Tensor:
    res = _try_npu("npu_triu_backward", grad_output, diagonal)
    if res is not _MISS:
        return res
    return torch.triu(grad_output, diagonal)


def max_pool2d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    kernel_size,
    stride,
    padding,
    dilation=(1, 1),
    ceil_mode: bool = False,
) -> torch.Tensor:
    """Tiled pools run the NPU Gather kernel; anything else uses CPU indices."""
    kernel = _to_pair(kernel_size)
    st = _to_pair(stride) if stride is not None else kernel
    pd = _to_pair(padding)
    dl = _to_pair(dilation)
    tiled = (
        st == kernel
        and pd == [0, 0]
        and dl == [1, 1]
        and not ceil_mode
        and input.shape[2] % st[0] == 0
        and input.shape[3] % st[1] == 0
    )
    if tiled:
        res = _try_npu(
            "npu_max_pool2d_backward", grad_output, input, kernel, st, pd
        )
        if res is not _MISS:
            return res
    with torch.enable_grad():
        xc = input.detach().requires_grad_(True)
        out_c, _ = torch.nn.functional.max_pool2d_with_indices(
            xc, kernel, st, pd, dl, ceil_mode, True
        )
        out_c.backward(grad_output)
        return xc.grad


def rmsnorm_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> list[torch.Tensor]:
    res = _try_npu("npu_rmsnorm_backward", grad_output, input, weight, eps)
    if res is not _MISS:
        return res
    go = grad_output.float()
    in_f = input.float()
    w_f = weight.float()
    rms = torch.sqrt(in_f.pow(2).mean(-1, keepdim=True) + eps)
    xn = in_f / rms
    grad_w = (go * xn).sum(dim=tuple(range(go.dim() - 1))).to(weight.dtype)
    dl_dxn = go * w_f
    correction = (dl_dxn * xn).mean(-1, keepdim=True)
    grad_in = ((dl_dxn - xn * correction) / rms).to(grad_output.dtype)
    return [grad_in, grad_w]


def adam_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
) -> list[torch.Tensor]:
    res = _try_npu(
        "npu_adam_step", param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, eps, weight_decay, step
    )
    if res is not _MISS:
        return res
    if weight_decay != 0:
        grad = grad + param * weight_decay
    exp_avg = exp_avg * beta1 + grad * (1.0 - beta1)
    exp_avg_sq = exp_avg_sq * beta2 + (grad * grad) * (1.0 - beta2)
    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)
    step_val = (exp_avg / bc1) / (torch.sqrt(exp_avg_sq / bc2) + eps)
    param = param - step_val * lr
    return [param, exp_avg, exp_avg_sq]


def adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
) -> list[torch.Tensor]:
    res = _try_npu(
        "npu_adamw_step", param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, eps, weight_decay, step
    )
    if res is not _MISS:
        return res
    # AdamW: decoupled weight decay applied directly to weights
    if weight_decay != 0.0:
        param = param * (1.0 - lr * weight_decay)
    exp_avg = exp_avg * beta1 + grad * (1.0 - beta1)
    exp_avg_sq = exp_avg_sq * beta2 + (grad * grad) * (1.0 - beta2)
    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)
    step_val = (exp_avg / bc1) / (torch.sqrt(exp_avg_sq / bc2) + eps)
    param = param - step_val * lr
    return [param, exp_avg, exp_avg_sq]



def sgd_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    lr: float,
    momentum: float,
    weight_decay: float,
    dampening: float,
    nesterov: bool,
    has_momentum_buffer: bool,
) -> list[torch.Tensor]:
    res = _try_npu(
        "npu_sgd_step",
        param,
        grad,
        momentum_buffer,
        lr,
        momentum,
        weight_decay,
        dampening,
        nesterov,
        has_momentum_buffer,
    )
    if res is not _MISS:
        return res
    effective_grad = grad
    if weight_decay != 0.0:
        effective_grad = grad + param * weight_decay
    new_buf = momentum_buffer
    if momentum != 0.0:
        if not has_momentum_buffer:
            new_buf = effective_grad.clone()
        else:
            new_buf = momentum_buffer * momentum + effective_grad * (1.0 - dampening)
        if nesterov:
            update_dir = effective_grad + new_buf * momentum
        else:
            update_dir = new_buf
    else:
        update_dir = effective_grad
    param = param - update_dir * lr
    return [param, new_buf]


