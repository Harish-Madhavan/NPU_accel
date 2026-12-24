"""
Hardware-Accelerated Transformer Architecture for Intel NPU.
Provides fused QKV, fused MLP, and hardware-offloaded state registers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from intel_npu_acceleration.nn import NPUStatefulKVCache


@dataclass
class NPUTransformerConfig:
    dim: int = 576
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: int = 3
    vocab_size: int = 49152
    hidden_dim: int = 1536
    norm_eps: float = 1e-5
    max_seq_len: int = 256
    rope_theta: float = 100000.0
    head_dim: int | None = None
    sliding_window: int | None = None
    qkv_bias: bool = False
    qk_norm: bool = False
    hidden_act: str = "silu"
    rope_scaling: dict[str, Any] | None = None
    attn_scale: float | None = None
    kv_cache_dtype: str = "fp32"
    gemma_rmsnorm: bool = False
    attn_logit_softcapping: float | None = None
    final_logit_softcapping: float | None = None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, weight_offset: float = 0.0):
        super().__init__()
        self.eps = eps
        self.weight_offset = weight_offset
        self.weight = nn.Parameter(torch.zeros(dim) if weight_offset != 0.0 else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        variance = x_f.pow(2).mean(-1, keepdim=True)
        normed = (x_f * torch.rsqrt(variance + self.eps)).to(x.dtype)
        return normed * (self.weight + self.weight_offset) if self.weight_offset != 0.0 else normed * self.weight


def precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 100000.0,
    rope_scaling: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    if rope_scaling:
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
        factor = float(rope_scaling.get("factor", 1.0))
        if rope_type == "linear" and factor != 1.0:
            freqs = freqs / factor
        elif rope_type == "llama3" and factor != 1.0:
            low_freq_factor = float(rope_scaling.get("low_freq_factor", 1.0))
            high_freq_factor = float(rope_scaling.get("high_freq_factor", 4.0))
            orig_max_pos = float(rope_scaling.get("original_max_position_embeddings", 8192))
            low_wavelen = orig_max_pos / low_freq_factor
            high_wavelen = orig_max_pos / high_freq_factor
            wavelens = 2.0 * math.pi / freqs
            scaled_freqs = []
            for freq, wavelen in zip(freqs, wavelens, strict=True):
                if wavelen < high_wavelen:
                    scaled_freqs.append(freq)
                elif wavelen > low_wavelen:
                    scaled_freqs.append(freq / factor)
                else:
                    smooth = (orig_max_pos / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
                    scaled_freqs.append((1.0 - smooth) * freq / factor + smooth * freq)
            freqs = torch.stack(scaled_freqs)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    cos = cos.view(1, cos.shape[0], 1, cos.shape[1])
    sin = sin.view(1, sin.shape[0], 1, sin.shape[1])
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class FusedStatefulAttention(nn.Module):
    def __init__(self, args: NPUTransformerConfig):
        super().__init__()
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = args.head_dim or args.dim // args.n_heads

        self.q_dim = args.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.inv_sqrt_d = 1.0 / math.sqrt(args.attn_scale if args.attn_scale else self.head_dim)
        self.attn_logit_softcapping = args.attn_logit_softcapping

        # Fused QKV Projection: single GEMM replaces 3 separate linear passes per layer
        self.wqkv = nn.Linear(args.dim, self.q_dim + 2 * self.kv_dim, bias=args.qkv_bias)
        self.wo = nn.Linear(self.q_dim, args.dim, bias=False)
        norm_offset = 1.0 if args.gemma_rmsnorm else 0.0
        self.q_norm = RMSNorm(self.head_dim, eps=args.norm_eps, weight_offset=norm_offset) if args.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=args.norm_eps, weight_offset=norm_offset) if args.qk_norm else None

        # Zero-transpose GQA KV state layout: [n_kv_heads, max_seq_len, 1, head_dim]
        # Keeps dim=1 as sequence axis for NPUStatefulKVCache while eliminating repeat_kv and cache transposes
        cache_dtype = torch.float16 if args.kv_cache_dtype == "fp16" else torch.float32
        self.cache_k = NPUStatefulKVCache(self.n_kv_heads, args.max_seq_len, 1, self.head_dim, dtype=cache_dtype)
        self.cache_v = NPUStatefulKVCache(self.n_kv_heads, args.max_seq_len, 1, self.head_dim, dtype=cache_dtype)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.wqkv(x)
        xq, xk, xv = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        if self.q_norm is not None:
            xq = self.q_norm(xq)
        if self.k_norm is not None:
            xk = self.k_norm(xk)

        xq = apply_rotary_emb(xq, freqs_cos, freqs_sin)
        xk = apply_rotary_emb(xk, freqs_cos, freqs_sin)

        # Zero-transpose GQA batched attention when bsz == 1; general batched path when bsz > 1
        if bsz == 1:
            k_in = xk.squeeze(0).transpose(0, 1).unsqueeze(2)
            v_in = xv.squeeze(0).transpose(0, 1).unsqueeze(2)

            keys = self.cache_k(k_in).squeeze(2)
            values = self.cache_v(v_in).squeeze(2)

            xq_gqa = xq.squeeze(0).transpose(0, 1).reshape(self.n_kv_heads, self.n_rep * seqlen, self.head_dim)
            scores = torch.matmul(xq_gqa, keys.transpose(-2, -1)) * self.inv_sqrt_d
            if self.attn_logit_softcapping is not None:
                cap = self.attn_logit_softcapping
                scores = torch.tanh(scores / cap) * cap
            if mask.shape[-2] == 1 and seqlen > 1:
                mask_4d = mask.expand(1, 1, seqlen, mask.shape[-1])
            else:
                mask_4d = mask
            scores = (
                scores.view(self.n_kv_heads, self.n_rep, seqlen, -1) + mask_4d
            ).view(self.n_kv_heads, self.n_rep * seqlen, -1)
            probs = torch.softmax(scores, dim=-1)
            output = torch.matmul(probs, values)
            output = output.view(self.n_heads, seqlen, self.head_dim).transpose(0, 1).reshape(bsz, seqlen, self.q_dim)
        else:
            # General bsz > 1 eager/batched path
            k_b = xk.transpose(1, 2)  # [bsz, n_kv_heads, seqlen, head_dim]
            v_b = xv.transpose(1, 2)
            if self.n_rep > 1:
                k_b = k_b.unsqueeze(2).expand(bsz, self.n_kv_heads, self.n_rep, seqlen, self.head_dim).reshape(
                    bsz, self.n_heads, seqlen, self.head_dim
                )
                v_b = v_b.unsqueeze(2).expand(bsz, self.n_kv_heads, self.n_rep, seqlen, self.head_dim).reshape(
                    bsz, self.n_heads, seqlen, self.head_dim
                )
            xq_b = xq.transpose(1, 2)  # [bsz, n_heads, seqlen, head_dim]
            scores = torch.matmul(xq_b, k_b.transpose(-2, -1)) * self.inv_sqrt_d
            if self.attn_logit_softcapping is not None:
                cap = self.attn_logit_softcapping
                scores = torch.tanh(scores / cap) * cap
            if mask is not None:
                scores = scores + mask[..., :seqlen]
            probs = torch.softmax(scores, dim=-1)
            output = torch.matmul(probs, v_b).transpose(1, 2).reshape(bsz, seqlen, self.q_dim)
        return self.wo(output)


class FusedMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, hidden_act: str = "silu"):
        super().__init__()
        # Fused Gate-Up Projection: single GEMM replaces 2 separate linear passes
        self.gate_up_proj = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.hidden_dim = hidden_dim
        self.hidden_act = hidden_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        gate, up = torch.split(gate_up, [self.hidden_dim, self.hidden_dim], dim=-1)
        if self.hidden_act in ("gelu_pytorch_tanh", "gelu"):
            act_gate = torch.nn.functional.gelu(gate, approximate="tanh" if self.hidden_act == "gelu_pytorch_tanh" else "none")
        else:
            act_gate = torch.nn.functional.silu(gate)
        return self.down_proj(act_gate * up)


class StatefulTransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: NPUTransformerConfig):
        super().__init__()
        self.attention = FusedStatefulAttention(args)
        self.mlp = FusedMLP(args.dim, args.hidden_dim, hidden_act=args.hidden_act)
        norm_offset = 1.0 if args.gemma_rmsnorm else 0.0
        self.input_layernorm = RMSNorm(args.dim, eps=args.norm_eps, weight_offset=norm_offset)
        self.post_attention_layernorm = RMSNorm(args.dim, eps=args.norm_eps, weight_offset=norm_offset)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        att_out = self.attention(self.input_layernorm(x), freqs_cos, freqs_sin, mask)
        h = x + att_out
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out


class StatefulCausalLM(nn.Module):
    """Zero-transfer autoregressive causal language model for Intel NPU."""

    def __init__(self, config: NPUTransformerConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([StatefulTransformerBlock(i, config) for i in range(config.n_layers)])
        norm_offset = 1.0 if config.gemma_rmsnorm else 0.0
        self.norm = RMSNorm(config.dim, eps=config.norm_eps, weight_offset=norm_offset)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.embed_tokens(tokens)
        for layer in self.layers:
            h = layer(h, freqs_cos, freqs_sin, mask)
        h = self.norm(h)
        logits = self.lm_head(h)
        if self.config.final_logit_softcapping is not None:
            cap = self.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
        return logits

    def reset_hardware_cache(self) -> None:
        """Reset internal KV-cache state registers."""
        for layer in self.layers:
            layer.attention.cache_k.reset()
            layer.attention.cache_v.reset()

    def load_huggingface_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Map Llama/Mistral/Qwen/Phi-family Hugging Face weights into fused projections."""
        required = ["model.embed_tokens.weight", "model.norm.weight"]
        for i in range(self.config.n_layers):
            has_fused_qkv = f"model.layers.{i}.self_attn.qkv_proj.weight" in state_dict
            if not has_fused_qkv:
                required.extend(
                    [
                        f"model.layers.{i}.self_attn.{name}_proj.weight"
                        for name in ("q", "k", "v")
                    ]
                )
            required.append(f"model.layers.{i}.self_attn.o_proj.weight")

            has_fused_mlp = f"model.layers.{i}.mlp.gate_up_proj.weight" in state_dict
            if not has_fused_mlp:
                required.extend(
                    [
                        f"model.layers.{i}.mlp.{name}_proj.weight"
                        for name in ("gate", "up")
                    ]
                )
            required.append(f"model.layers.{i}.mlp.down_proj.weight")
            required.extend(
                [
                    f"model.layers.{i}.input_layernorm.weight",
                    f"model.layers.{i}.post_attention_layernorm.weight",
                ]
            )
        missing = [key for key in required if key not in state_dict]
        if missing:
            preview = ", ".join(missing[:8])
            more = f" (and {len(missing) - 8} more)" if len(missing) > 8 else ""
            raise ValueError(
                "Checkpoint does not match the supported Llama/Mistral/Qwen/Phi weight layout; "
                f"missing: {preview}{more}"
            )

        embed_weight = state_dict["model.embed_tokens.weight"].float()
        new_sd = {
            "embed_tokens.weight": embed_weight,
            "lm_head.weight": state_dict.get("lm_head.weight", embed_weight).float(),
            "norm.weight": state_dict["model.norm.weight"].float(),
        }
        for i in range(self.config.n_layers):
            fused_qkv_key = f"model.layers.{i}.self_attn.qkv_proj.weight"
            if fused_qkv_key in state_dict:
                wqkv = state_dict[fused_qkv_key].float()
            else:
                wq = state_dict[f"model.layers.{i}.self_attn.q_proj.weight"].float()
                wk = state_dict[f"model.layers.{i}.self_attn.k_proj.weight"].float()
                wv = state_dict[f"model.layers.{i}.self_attn.v_proj.weight"].float()
                wqkv = torch.cat([wq, wk, wv], dim=0)

            fused_mlp_key = f"model.layers.{i}.mlp.gate_up_proj.weight"
            if fused_mlp_key in state_dict:
                gate_up = state_dict[fused_mlp_key].float()
            else:
                gate = state_dict[f"model.layers.{i}.mlp.gate_proj.weight"].float()
                up = state_dict[f"model.layers.{i}.mlp.up_proj.weight"].float()
                gate_up = torch.cat([gate, up], dim=0)

            new_sd[f"layers.{i}.attention.wqkv.weight"] = wqkv
            if self.config.qkv_bias:
                bq = state_dict.get(f"model.layers.{i}.self_attn.q_proj.bias")
                bk = state_dict.get(f"model.layers.{i}.self_attn.k_proj.bias")
                bv = state_dict.get(f"model.layers.{i}.self_attn.v_proj.bias")
                if bq is not None and bk is not None and bv is not None:
                    new_sd[f"layers.{i}.attention.wqkv.bias"] = torch.cat([bq, bk, bv], dim=0).float()
                else:
                    new_sd[f"layers.{i}.attention.wqkv.bias"] = torch.zeros(
                        wqkv.shape[0], dtype=torch.float32
                    )
            if self.config.qk_norm:
                qn = state_dict.get(f"model.layers.{i}.self_attn.q_norm.weight")
                kn = state_dict.get(f"model.layers.{i}.self_attn.k_norm.weight")
                if qn is not None:
                    new_sd[f"layers.{i}.attention.q_norm.weight"] = qn.float()
                if kn is not None:
                    new_sd[f"layers.{i}.attention.k_norm.weight"] = kn.float()
            new_sd[f"layers.{i}.attention.wo.weight"] = state_dict[f"model.layers.{i}.self_attn.o_proj.weight"].float()
            new_sd[f"layers.{i}.mlp.gate_up_proj.weight"] = gate_up
            new_sd[f"layers.{i}.mlp.down_proj.weight"] = state_dict[f"model.layers.{i}.mlp.down_proj.weight"].float()
            new_sd[f"layers.{i}.input_layernorm.weight"] = state_dict[f"model.layers.{i}.input_layernorm.weight"].float()
            new_sd[f"layers.{i}.post_attention_layernorm.weight"] = state_dict[f"model.layers.{i}.post_attention_layernorm.weight"].float()
        self.load_state_dict(new_sd, strict=False)
