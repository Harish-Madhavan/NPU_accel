"""
High-Level Causal Language Model Inference Engine for Intel NPU.
Provides standard from_pretrained, generate, and stream_generate APIs.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import platform
import re
import time
from typing import TYPE_CHECKING, Any

import torch

import intel_npu_acceleration as npu
from intel_npu_acceleration.llm.model import (
    NPUTransformerConfig,
    StatefulCausalLM,
    precompute_freqs_cis,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from intel_npu_acceleration.frontend.graph_module import NPUGraphModule

logger = logging.getLogger("intel_npu_acceleration.llm")
_SUPPORTED_HF_MODEL_TYPES = {"llama", "mistral", "qwen2", "qwen3", "gemma2", "phi3"}
_SUPPORTED_ROPE_SCALING_TYPES = {"default", "linear", "llama3"}


def _from_pretrained_with_fallback(loader: Any, model_id: str, **kwargs: Any) -> Any:
    """Retry online only for a missing cached remote model, not arbitrary failures."""
    try:
        return loader.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError as exc:
        message = str(exc).lower()
        cache_miss = any(
            marker in message
            for marker in ("cached files", "cached file", "local cache", "local_files_only")
        )
        if os.path.isdir(model_id) or not cache_miss:
            raise
        try:
            return loader.from_pretrained(model_id, local_files_only=False, **kwargs)
        except Exception as fallback_exc:
            raise RuntimeError(
                f"Local cache load failed ({exc}); online load also failed ({fallback_exc})"
            ) from fallback_exc


def _validate_hf_config(hf_config: Any) -> None:
    """Reject architectures whose semantics the fused Llama-family graph cannot preserve."""
    model_type = getattr(hf_config, "model_type", None)
    if model_type not in _SUPPORTED_HF_MODEL_TYPES:
        supported = ", ".join(sorted(_SUPPORTED_HF_MODEL_TYPES))
        raise ValueError(
            f"Unsupported Hugging Face model_type={model_type!r}; supported types: {supported}."
        )
    hidden_act = getattr(hf_config, "hidden_act", "silu")
    if hidden_act not in ("silu", "swish", "gelu_pytorch_tanh", "gelu"):
        raise ValueError(f"NPUCausalLM does not support hidden_act={hidden_act!r}.")
    if getattr(hf_config, "mlp_bias", False):
        raise ValueError("NPUCausalLM does not yet support MLP projection biases.")
    rope_scaling = getattr(hf_config, "rope_scaling", None)
    if rope_scaling:
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
        if rope_type not in _SUPPORTED_ROPE_SCALING_TYPES:
            raise ValueError(f"NPUCausalLM does not yet support rope_scaling type={rope_type!r}.")
    n_heads = getattr(hf_config, "num_attention_heads", 0)
    n_kv_heads = getattr(hf_config, "num_key_value_heads", None) or n_heads
    head_dim = getattr(hf_config, "head_dim", None)
    if not n_heads or not n_kv_heads or n_heads % n_kv_heads:
        raise ValueError("The attention head counts must be positive and divisible for GQA.")
    resolved_head_dim = head_dim or getattr(hf_config, "hidden_size", 0) // n_heads
    if not resolved_head_dim or resolved_head_dim % 2:
        raise ValueError("NPUCausalLM requires an even, positive attention head dimension for RoPE.")
    hidden_size = getattr(hf_config, "hidden_size", 0)
    if not head_dim and (not hidden_size or hidden_size % n_heads):
        raise ValueError("hidden_size must be divisible by num_attention_heads when head_dim is omitted.")


def _sample_token(
    logits: torch.Tensor,
    temperature: float,
    repetition_penalty: float,
    seen_token_ids: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    """Sample one token while reusing a tensor of seen IDs across decode steps."""
    flat_logits = logits.reshape(-1)
    original_values = None
    if repetition_penalty > 1.0 and seen_token_ids.numel():
        original_values = flat_logits.index_select(0, seen_token_ids).clone()
        penalized = torch.where(
            original_values < 0,
            original_values * repetition_penalty,
            original_values / repetition_penalty,
        )
        flat_logits.index_copy_(0, seen_token_ids, penalized)
    try:
        if temperature > 0.0:
            scaled = flat_logits.float() / temperature
            if top_k > 0 and top_k < scaled.numel():
                kth = torch.topk(scaled, top_k).values[-1]
                scaled = scaled.masked_fill(scaled < kth, float("-inf"))
            probs = torch.softmax(scaled, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = (cum_probs - sorted_probs) >= top_p
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                sorted_probs /= sorted_probs.sum().clamp(min=1e-12)
                sampled = int(torch.multinomial(sorted_probs, num_samples=1))
                return int(sorted_idx[sampled])
            return int(torch.multinomial(probs, num_samples=1))
        return int(torch.argmax(flat_logits))
    finally:
        if original_values is not None:
            flat_logits.index_copy_(0, seen_token_ids, original_values)


class NPUCausalLM:
    """High-performance Causal Language Model running on Intel Core Ultra NPU."""

    def __init__(
        self,
        npu_model: NPUGraphModule,
        raw_model: StatefulCausalLM | None,
        tokenizer: Any,
        config: NPUTransformerConfig,
        model_id: str = "custom",
    ):
        self.npu_model = npu_model
        self.raw_model = raw_model
        self.tokenizer = tokenizer
        self.config = config
        self.model_id = model_id
        self.last_metrics: dict[str, float] = {}

        # Precompute static RoPE tables & slice views matching compiled graph precision
        self.freqs_cos, self.freqs_sin = precompute_freqs_cis(
            config.head_dim or config.dim // config.n_heads,
            config.max_seq_len * 2,
            config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        input_dtype = torch.float16
        if hasattr(npu_model, "target_torch_dtypes") and len(npu_model.target_torch_dtypes) > 1:
            input_dtype = npu_model.target_torch_dtypes[1]

        self.freqs_cos = self.freqs_cos.to(input_dtype)
        self.freqs_sin = self.freqs_sin.to(input_dtype)
        self._cached_cos = [self.freqs_cos[i : i + 1] for i in range(config.max_seq_len * 2)]
        self._cached_sin = [self.freqs_sin[i : i + 1] for i in range(config.max_seq_len * 2)]

        # Pre-allocate static input buffers for zero-allocation token decode
        self._input_t = torch.zeros((1, 1), dtype=torch.long)
        mask_dtype = input_dtype
        if hasattr(npu_model, "target_torch_dtypes") and len(npu_model.target_torch_dtypes) > 3:
            mask_dtype = npu_model.target_torch_dtypes[3]
        self._mask = torch.full((1, 1, 1, config.max_seq_len), float("-inf"), dtype=mask_dtype)
        self._seen_token_ids = torch.zeros(config.max_seq_len + 1, dtype=torch.long)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str,
        max_seq_len: int = 256,
        precision: str = "fp16",
        quantization: str = "none",
        kv_cache_dtype: str = "fp32",
        cache_dir: str | None = None,
        force_recompile: bool = False,
        **kwargs: Any,
    ) -> NPUCausalLM:
        """Load and instantiate a hardware-accelerated LLM for Intel NPU."""
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        npu.enable_turbo()
        npu.set_performance_hint("LATENCY")
        revision_kwargs = {"revision": kwargs["revision"]} if "revision" in kwargs else {}

        # Resolve persistent binary cache location
        resolved_cache_dir = cache_dir or npu.get_cache_dir() or os.path.abspath("npu_cache")
        os.makedirs(resolved_cache_dir, exist_ok=True)

        # Load Tokenizer
        logger.info(f"Loading tokenizer for '{model_id_or_path}'...")
        tokenizer = _from_pretrained_with_fallback(AutoTokenizer, model_id_or_path, **revision_kwargs)

        # Inspect HuggingFace architecture configuration
        hf_config = _from_pretrained_with_fallback(AutoConfig, model_id_or_path, **revision_kwargs)
        _validate_hf_config(hf_config)

        n_heads = getattr(hf_config, "num_attention_heads", 9)
        n_kv_heads = getattr(hf_config, "num_key_value_heads", None) or n_heads
        model_type = getattr(hf_config, "model_type", None)
        has_qkv_bias = bool(getattr(hf_config, "attention_bias", False) or model_type == "qwen2")
        cfg = NPUTransformerConfig(
            dim=getattr(hf_config, "hidden_size", 576),
            n_layers=getattr(hf_config, "num_hidden_layers", 30),
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            vocab_size=getattr(hf_config, "vocab_size", 49152),
            hidden_dim=getattr(hf_config, "intermediate_size", 1536),
            norm_eps=getattr(hf_config, "rms_norm_eps", 1e-5),
            max_seq_len=max_seq_len,
            rope_theta=getattr(hf_config, "rope_theta", 100000.0),
            head_dim=getattr(hf_config, "head_dim", None),
            sliding_window=getattr(hf_config, "sliding_window", None),
            qkv_bias=has_qkv_bias,
            qk_norm=(model_type == "qwen3"),
            hidden_act=getattr(hf_config, "hidden_act", "silu"),
            rope_scaling=getattr(hf_config, "rope_scaling", None),
            attn_scale=getattr(hf_config, "query_pre_attn_scalar", None),
            kv_cache_dtype=kv_cache_dtype,
            gemma_rmsnorm=(model_type == "gemma2"),
            attn_logit_softcapping=getattr(hf_config, "attn_logit_softcapping", None),
            final_logit_softcapping=getattr(hf_config, "final_logit_softcapping", None),
        )
        clean_name = re.sub(r"[^\w\-.]", "_", os.path.basename(model_id_or_path.rstrip("/\\")))
        try:
            import openvino as ov

            ov_version = getattr(ov, "__version__", "unknown")
        except Exception:
            ov_version = "unknown"
        identity = {
            "model": model_id_or_path,
            "revision": kwargs.get("revision", "main"),
            "config": hf_config.to_dict() if hasattr(hf_config, "to_dict") else vars(hf_config),
            "max_seq_len": max_seq_len,
            "precision": precision,
            "quantization": quantization,
            "kv_cache_dtype": kv_cache_dtype,
            "openvino_version": ov_version,
            "platform": platform.platform(),
        }
        fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        blob_path = os.path.join(
            resolved_cache_dir,
            f"{clean_name}_seq{max_seq_len}_{quantization}_{precision}_{fingerprint}_gqa_l0.blob",
        )

        # 1. Fast Path: Instant Hardware Binary Reload
        if os.path.exists(blob_path) and not force_recompile:
            logger.info(f"Loading pre-compiled Level Zero hardware executable from: {blob_path}")
            t0 = time.perf_counter()
            npu_model = npu.import_compiled_model(
                blob_path,
                performance_hint="LATENCY",
                num_streams=1,
                clone_outputs=False,
            )
            logger.info(f"NPU hardware binary loaded in {time.perf_counter() - t0:.2f}s!")
            return cls(npu_model=npu_model, raw_model=None, tokenizer=tokenizer, config=cfg, model_id=model_id_or_path)

        # 2. Compile Path: Load Weights and Compile
        logger.info(f"Compiling '{model_id_or_path}' into native NPU hardware binary...")
        raw_model = StatefulCausalLM(cfg).eval()

        hf_model = _from_pretrained_with_fallback(
            AutoModelForCausalLM, model_id_or_path, dtype=torch.float32, **revision_kwargs
        )

        if not getattr(hf_config, "tie_word_embeddings", False) and "lm_head.weight" not in hf_model.state_dict():
            raise ValueError("This checkpoint has untied embeddings but does not contain lm_head.weight.")

        raw_model.load_huggingface_state_dict(hf_model.state_dict())
        del hf_model
        gc.collect()

        if quantization in ("int8", "int4", "int4_sym"):
            logger.info(f"Applying {quantization.upper()} weight quantization for maximum NPU hardware efficiency...")
            if quantization == "int4_sym":
                # Keep sensitive vocab projection in INT8 while compressing transformer body to INT4
                orig_head_w = raw_model.lm_head.weight.data.clone()
                npu.nn.quantize(raw_model, mode="int4_sym")
                raw_model.lm_head.weight.data = orig_head_w
                npu.nn.quantize(raw_model.lm_head, mode="int8")
            else:
                npu.nn.quantize(raw_model, mode=quantization)

        compile_input_token = torch.tensor([[65]], dtype=torch.long)
        rotary_dim = (cfg.head_dim or cfg.dim // cfg.n_heads) // 2
        compile_cos = torch.zeros(1, rotary_dim)
        compile_sin = torch.zeros(1, rotary_dim)
        compile_mask = torch.zeros(1, 1, 1, cfg.max_seq_len)

        t_compile = time.perf_counter()
        npu_model = npu.compile_to_npu(
            raw_model,
            (compile_input_token, compile_cos, compile_sin, compile_mask),
            strict=True,
            precision=precision,
            performance_hint="LATENCY",
            clone_outputs=False,
        )
        logger.info(f"NPU compilation completed in {time.perf_counter() - t_compile:.2f}s!")

        # Export binary blob for instant future loads
        try:
            npu.export_compiled_model(npu_model, blob_path)
            logger.info(f"Saved compiled hardware binary to '{blob_path}'")
        except Exception as e:
            logger.debug(f"Failed to export binary blob: {e}")

        return cls(npu_model=npu_model, raw_model=raw_model, tokenizer=tokenizer, config=cfg, model_id=model_id_or_path)

    def reset_states(self) -> None:
        """Reset NPU hardware state registers and KV cache for a new sequence."""
        self.npu_model.reset_states()
        if self.raw_model is not None:
            self.raw_model.reset_hardware_cache()

    def _tokenize_prompt(self, prompt: str | list[dict[str, str]]) -> list[int]:
        if isinstance(prompt, str):
            encoded = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
        elif isinstance(prompt, list):
            apply_template = getattr(self.tokenizer, "apply_chat_template", None)
            if apply_template is None:
                raise ValueError("A list of chat messages requires a tokenizer with a chat template.")
            encoded = apply_template(prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        else:
            raise TypeError("prompt must be text or a list of chat messages")
        if isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        if isinstance(encoded, torch.Tensor):
            if encoded.ndim == 2 and encoded.shape[0] != 1:
                raise ValueError("NPUCausalLM currently accepts one prompt at a time.")
            tokens = encoded.reshape(-1).tolist()
        else:
            tokens = list(encoded)
        if not tokens:
            bos_token_id = getattr(self.tokenizer, "bos_token_id", None)
            if bos_token_id is None:
                raise ValueError("The tokenizer produced an empty prompt and has no BOS token.")
            tokens = [int(bos_token_id)]
        return [int(token) for token in tokens]

    def _mark_visible_position(self, mask: torch.Tensor, position: int) -> None:
        window = self.config.sliding_window
        if window is not None and window > 0:
            expired = max(0, position - window + 1)
            if expired:
                mask[..., :expired] = float("-inf")
        mask[0, 0, 0, position] = 0.0

    def stream_generate(
        self,
        prompt: str | list[dict[str, str]],
        max_new_tokens: int = 50,
        temperature: float = 0.0,
        repetition_penalty: float = 1.1,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> Iterator[str]:
        """Generate text in streaming mode, yielding decoded token strings in real-time."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if max_new_tokens == 0:
            self.last_metrics = {
                "tokens_generated": 0,
                "ttft_ms": 0.0,
                "avg_decode_ms": 0.0,
                "throughput_tok_s": 0.0,
                "total_time_s": 0.0,
            }
            return
        tokens = self._tokenize_prompt(prompt)
        tokens = tokens[-self.config.max_seq_len :]
        max_new_tokens = min(max_new_tokens, self.config.max_seq_len - len(tokens) + 1)
        self.reset_states()

        input_t = self._input_t
        mask = self._mask
        mask.fill_(float("-inf"))

        cached_cos = self._cached_cos
        cached_sin = self._cached_sin
        config = self.config
        seen_token_ids = self._seen_token_ids
        seen_token_ids[: len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        seen_token_count = len(tokens)

        t_start = time.perf_counter()
        decode_latencies: list[float] = []
        generated_tokens = list(tokens)

        infer_fn = getattr(self.npu_model, "infer_direct", self.npu_model)

        with torch.inference_mode():
            # Prefill Phase
            for start_pos, tok_id in enumerate(tokens[:-1]):
                input_t[0, 0] = tok_id
                cos = cached_cos[start_pos]
                sin = cached_sin[start_pos]
                self._mark_visible_position(mask, start_pos)
                infer_fn(input_t, cos, sin, mask)

            t_prefill_done = time.perf_counter()
            ttft_ms = (t_prefill_done - t_start) * 1000.0

            # Decode Phase
            next_token = tokens[-1]
            start_pos = len(tokens) - 1
            use_pipelined = (
                hasattr(self.npu_model, "infer_direct_async")
                and hasattr(self.npu_model, "wait_direct")
            )

            if use_pipelined:
                # Prime the NPU pipeline with the first decode step
                curr_pos = start_pos
                input_t[0, 0] = next_token
                cos = cached_cos[curr_pos]
                sin = cached_sin[curr_pos]
                self._mark_visible_position(mask, curr_pos)
                t0 = time.perf_counter()
                self.npu_model.infer_direct_async(input_t, cos, sin, mask)
                pending_async = True

                try:
                    for step in range(max_new_tokens):
                        logits = self.npu_model.wait_direct()
                        pending_async = False
                        decode_latencies.append((time.perf_counter() - t0) * 1000.0)

                        chosen_token = _sample_token(
                            logits,
                            temperature,
                            repetition_penalty,
                            seen_token_ids[:seen_token_count],
                            top_k=top_k,
                            top_p=top_p,
                        )
                        seen_token_ids[seen_token_count] = chosen_token
                        seen_token_count += 1
                        generated_tokens.append(chosen_token)

                        # Dispatch next token inference asynchronously into NPU hardware pipeline
                        next_step = step + 1
                        next_pos = start_pos + next_step
                        is_done = (
                            next_step >= max_new_tokens
                            or next_pos >= config.max_seq_len
                            or chosen_token == self.tokenizer.eos_token_id
                        )

                        if not is_done:
                            input_t[0, 0] = chosen_token
                            cos = cached_cos[next_pos]
                            sin = cached_sin[next_pos]
                            self._mark_visible_position(mask, next_pos)
                            t0 = time.perf_counter()
                            self.npu_model.infer_direct_async(input_t, cos, sin, mask)
                            pending_async = True

                        # Overlap CPU tokenizer decoding and streaming generator consumption with NPU execution!
                        tok_text = self.tokenizer.decode([chosen_token])
                        yield tok_text

                        if is_done:
                            break
                finally:
                    if pending_async:
                        try:
                            self.npu_model.wait_direct()
                        except Exception:
                            pass
            else:
                for step in range(max_new_tokens):
                    curr_pos = start_pos + step
                    if curr_pos >= config.max_seq_len:
                        break

                    input_t[0, 0] = next_token
                    cos = cached_cos[curr_pos]
                    sin = cached_sin[curr_pos]
                    self._mark_visible_position(mask, curr_pos)

                    t0 = time.perf_counter()
                    logits = infer_fn(input_t, cos, sin, mask)
                    decode_latencies.append((time.perf_counter() - t0) * 1000.0)

                    next_token = _sample_token(
                        logits,
                        temperature,
                        repetition_penalty,
                        seen_token_ids[:seen_token_count],
                        top_k=top_k,
                        top_p=top_p,
                    )
                    seen_token_ids[seen_token_count] = next_token
                    seen_token_count += 1
                    generated_tokens.append(next_token)
                    tok_text = self.tokenizer.decode([next_token])
                    yield tok_text

                    if next_token == self.tokenizer.eos_token_id:
                        break

        total_time_s = time.perf_counter() - t_start
        avg_decode_ms = sum(decode_latencies) / len(decode_latencies) if decode_latencies else 0.0
        throughput = (1000.0 / avg_decode_ms) if avg_decode_ms > 0 else 0.0

        self.last_metrics = {
            "tokens_generated": len(decode_latencies),
            "ttft_ms": ttft_ms,
            "avg_decode_ms": avg_decode_ms,
            "throughput_tok_s": throughput,
            "total_time_s": total_time_s,
        }

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        max_new_tokens: int = 50,
        temperature: float = 0.0,
        repetition_penalty: float = 1.1,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> str:
        """Generate text completion for a prompt, returning the full generated text."""
        result_parts = []
        for piece in self.stream_generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            top_k=top_k,
            top_p=top_p,
        ):
            result_parts.append(piece)
        return "".join(result_parts)
