"""Truncated transformer wrapper for extracting Q, K, V at a target attention layer.

Supports Gemma 3 (both multimodal Gemma3ForConditionalGeneration like 4B/12B and
text-only Gemma3ForCausalLM like 1B), Qwen 3, and Llama-style decoder architectures.
"""

from __future__ import annotations

import gc
import logging
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM

from .initialization import PartialScaledEmbedding

logger = logging.getLogger(__name__)


def _load_pretrained_lm(
    base_model_id: str,
    dtype: torch.dtype,
    hf_token: Optional[str] = None,
) -> nn.Module:
    """Load Gemma 3 multimodal (4B/12B) or standard text CausalLM transparently."""
    cfg = AutoConfig.from_pretrained(base_model_id, token=hf_token)
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": "sdpa",
        "token": hf_token,
        "low_cpu_mem_usage": True,
    }
    if getattr(cfg, "model_type", "") == "gemma3":
        from transformers import Gemma3ForConditionalGeneration

        return Gemma3ForConditionalGeneration.from_pretrained(base_model_id, **kwargs)
    return AutoModelForCausalLM.from_pretrained(base_model_id, **kwargs)


class _StopAtTargetLayer(Exception):
    """Internal control-flow signal to stop forward pass right after extracting Q, K, V."""

    def __init__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        self.q = q
        self.k = k
        self.v = v


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def extract_text_model(model: nn.Module) -> nn.Module:
    """Locate the underlying text decoder module (containing `embed_tokens` and `layers`)."""
    # transformers >= 4.52 multimodal Gemma 3: model.model.language_model
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        if hasattr(lm, "layers"):
            return lm
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model

    # transformers 4.50-4.51 multimodal Gemma 3: model.language_model.model
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "layers"):
            return lm
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model

    # Standard CausalLM (Gemma 3 1B, Qwen 3, Llama 3)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model

    if hasattr(model, "layers") and hasattr(model, "embed_tokens"):
        return model

    raise ValueError(f"Could not find text decoder with `.layers` and `.embed_tokens` in {type(model)}.")


class QKVExtractAttention(nn.Module):
    """Drop-in wrapper around a Hugging Face Attention module that stops and returns Q, K, V."""

    def __init__(self, orig_attn: nn.Module) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.head_dim = getattr(orig_attn, "head_dim", None)
        if self.head_dim is None:
            cfg = orig_attn.config
            self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

        self.scaling = float(getattr(orig_attn, "scaling", self.head_dim**-0.5))
        self.num_kv_groups = int(getattr(orig_attn, "num_key_value_groups", 1))
        self.softcap = getattr(orig_attn.config, "attn_logit_softcapping", None)

        is_sliding = getattr(orig_attn, "is_sliding", False) or (
            getattr(orig_attn, "layer_type", None) == "sliding_attention"
        )
        self.sliding_window = getattr(orig_attn, "sliding_window", None) if is_sliding else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        bsz, seq_len, _ = hidden_states.shape
        hidden_shape = (bsz, seq_len, -1, self.head_dim)

        q = self.orig_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.orig_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.orig_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        # Gemma 3 and Qwen 3 apply per-head QK RMSNorm before RoPE
        if hasattr(self.orig_attn, "q_norm") and self.orig_attn.q_norm is not None:
            q = self.orig_attn.q_norm(q)
        if hasattr(self.orig_attn, "k_norm") and self.orig_attn.k_norm is not None:
            k = self.orig_attn.k_norm(k)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        # Expand K/V heads for GQA / MQA
        num_q_heads = q.shape[1]
        num_kv_heads = k.shape[1]
        n_rep = num_q_heads // num_kv_heads
        k = _repeat_kv(k, n_rep)
        v = _repeat_kv(v, n_rep)

        raise _StopAtTargetLayer(q, k, v)


class TruncatedAIMModel(nn.Module):
    """Single shared frozen backbone truncated to `target_layer` with swappable teacher/student embeddings."""

    def __init__(
        self,
        text_model: nn.Module,
        student_embed: PartialScaledEmbedding,
        target_layer: int,
    ) -> None:
        super().__init__()
        total_layers = len(text_model.layers)
        if not (1 <= target_layer <= total_layers):
            raise ValueError(f"target_layer={target_layer} out of range [1, {total_layers}].")

        # Truncate to first `target_layer` layers (1-based) to save VRAM & compute
        text_model.layers = nn.ModuleList(list(text_model.layers[:target_layer]))
        self.text_model = text_model
        self.target_layer = target_layer

        # Freeze entire backbone and original teacher embeddings
        for p in self.text_model.parameters():
            p.requires_grad = False

        self.teacher_embed = self.text_model.embed_tokens
        self.student_embed = student_embed

        # Wrap the final (target_layer - 1) layer's self-attention to extract Q, K, V
        target_block = self.text_model.layers[target_layer - 1]
        self.qkv_extractor = QKVExtractAttention(target_block.self_attn)
        target_block.self_attn = self.qkv_extractor

        # Drop final MLP weights on the last layer (never executed due to early exit)
        if hasattr(target_block, "mlp"):
            target_block.mlp = nn.Identity()

        logger.info(
            "Truncated model to %d / %d layers | scaling=%.5f | sliding_window=%s | softcap=%s",
            target_layer,
            total_layers,
            self.qkv_extractor.scaling,
            self.qkv_extractor.sliding_window,
            self.qkv_extractor.softcap,
        )

    @property
    def scaling(self) -> float:
        return self.qkv_extractor.scaling

    @property
    def softcap(self) -> Optional[float]:
        return self.qkv_extractor.softcap

    @property
    def sliding_window(self) -> Optional[int]:
        return self.qkv_extractor.sliding_window

    def _run_to_qkv(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        try:
            self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
        except _StopAtTargetLayer as captured:
            return captured.q, captured.k, captured.v
        raise RuntimeError("Target attention layer did not trigger _StopAtTargetLayer.")

    @torch.no_grad()
    def forward_teacher(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.text_model.embed_tokens = self.teacher_embed
        return self._run_to_qkv(input_ids, attention_mask)

    def forward_student(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.text_model.embed_tokens = self.student_embed
        return self._run_to_qkv(input_ids, attention_mask)


def load_base_text_model(
    base_model_id: str,
    dtype: torch.dtype = torch.bfloat16,
    hf_token: Optional[str] = None,
    device: str = "cuda",
) -> tuple[nn.Module, torch.Tensor, float, Optional[int]]:
    """Load base model, discard multimodal vision tower to free VRAM, and return text backbone.

    Returns:
        (text_model, old_embed_weight, embed_scale, padding_idx)
    """
    logger.info("Loading base model %s (%s)...", base_model_id, dtype)
    full_model = _load_pretrained_lm(base_model_id, dtype=dtype, hf_token=hf_token)
    text_model = extract_text_model(full_model)

    orig_embed = text_model.embed_tokens
    old_weight = orig_embed.weight.detach().clone()

    raw_scale = getattr(orig_embed, "embed_scale", 1.0)
    embed_scale = float(raw_scale.item() if isinstance(raw_scale, torch.Tensor) else raw_scale)
    padding_idx = getattr(orig_embed, "padding_idx", None)

    # Detach text_model and drop vision tower / lm_head before moving to GPU
    del full_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    text_model.to(device=device, dtype=dtype)
    text_model.eval()
    return text_model, old_weight, embed_scale, padding_idx


def load_full_model_with_transferred_embeddings(
    base_model_id: str,
    embed_weight_path: str,
    dtype: torch.dtype = torch.bfloat16,
    hf_token: Optional[str] = None,
    device: str = "cuda",
) -> nn.Module:
    """Reassemble a full HF model with transferred embeddings and verified tied lm_head."""
    model = _load_pretrained_lm(base_model_id, dtype=dtype, hf_token=hf_token)
    ckpt = torch.load(embed_weight_path, map_location="cpu", weights_only=True)
    new_weight: torch.Tensor = ckpt["embed_weight"] if isinstance(ckpt, dict) else ckpt

    text_model = extract_text_model(model)
    old_vocab, hidden_dim = text_model.embed_tokens.weight.shape
    new_vocab, new_dim = new_weight.shape
    if new_dim != hidden_dim:
        raise ValueError(f"Hidden dim mismatch: checkpoint {new_dim} vs model {hidden_dim}")

    if new_vocab != old_vocab:
        model.resize_token_embeddings(new_vocab)

    with torch.no_grad():
        text_model.embed_tokens.weight.copy_(new_weight.to(dtype=text_model.embed_tokens.weight.dtype))

    # Critical for tied embeddings (Gemma 3, Qwen 3 0.6B-4B): ensure lm_head shares weights!
    model.tie_weights()
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    if out_emb is not None and in_emb.weight.data_ptr() != out_emb.weight.data_ptr():
        logger.warning("Input and output embeddings are NOT tied; copying weights to lm_head explicitly.")
        with torch.no_grad():
            out_emb.weight.copy_(in_emb.weight)

    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def export_hf_model_dir(
    base_model_id: str,
    target_tokenizer_id: str,
    embed_weight_path: str,
    export_dir: str,
    dtype: torch.dtype = torch.bfloat16,
    hf_token: Optional[str] = None,
) -> str:
    """Export a standalone HF model directory with transferred embeddings and new tokenizer.

    Can be passed directly to `lm_eval --model hf --model_args pretrained=<export_dir>`.
    """
    from transformers import AutoTokenizer

    model = load_full_model_with_transferred_embeddings(
        base_model_id=base_model_id,
        embed_weight_path=embed_weight_path,
        dtype=dtype,
        hf_token=hf_token,
        device="cpu",
    )
    tokenizer = AutoTokenizer.from_pretrained(target_tokenizer_id, use_fast=True, token=hf_token)
    model.save_pretrained(export_dir)
    tokenizer.save_pretrained(export_dir)
    del model
    gc.collect()
    logger.info("Exported full HF model + tokenizer to %s", export_dir)
    return export_dir
