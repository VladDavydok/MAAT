"""Attention Influence Modeling (AIM and AIM*) loss functions (MATT Section 3.4)."""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn.functional as F


def compute_segment_attention_weights(
    q_states: torch.Tensor,
    k_states: torch.Tensor,
    last_tokens: torch.Tensor,
    scaling: float,
    softcap: Optional[float] = None,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """Compute causal attention weights for segment query positions l_T(i).

    Args:
        q_states: [H, n, d_h] query states after RoPE (single sequence, unpadded).
        k_states: [H, n, d_h] key states after RoPE and GQA repeat_kv.
        last_tokens: [m] token indices l_T(i) of the last token in each segment.
        scaling: Attention logit scale (e.g. query_pre_attn_scalar**-0.5 in Gemma 3).
        softcap: Optional logit softcapping value.
        sliding_window: Optional local sliding-window attention size.

    Returns:
        attn_weights: [H, m, n] float32 attention probabilities.
    """
    seq_len = k_states.shape[1]
    device = q_states.device

    # Query states of segments: q_i = q_{l_T(i)} (Eq. 8)
    q_seg = q_states[:, last_tokens, :]  # [H, m, d_h]

    # Compute logits in fp32 for numerical stability
    scores = torch.matmul(q_seg.float(), k_states.float().transpose(-2, -1)) * scaling  # [H, m, n]

    if softcap is not None and softcap > 0:
        scores = torch.tanh(scores / softcap) * softcap

    # Causal mask: key j is visible to segment query at position p_i = last_tokens[i] iff j <= p_i
    key_pos = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, n]
    query_pos = last_tokens.unsqueeze(1)  # [m, 1]
    allowed = key_pos <= query_pos
    if sliding_window is not None and sliding_window > 0:
        allowed = allowed & (key_pos > (query_pos - sliding_window))

    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)  # [H, m, n], fp32
    return attn_weights


def compute_segment_weighted_values(
    attn_weights: torch.Tensor,
    v_states: torch.Tensor,
    seg_ids: torch.Tensor,
    num_segments: int,
    causal_only: bool = True,
) -> torch.Tensor:
    """Aggregate weighted value states v*_{i,j} = A_{i,j} v_j into segment states s_{i,k} (Eq. 5).

    Args:
        attn_weights: [H, m, n] attention probabilities for segment queries l_T(i).
        v_states: [H, n, d_h] value states after GQA repeat_kv.
        seg_ids: [n] segment ID (0..m-1) for each key/value token.
        num_segments: Number of segments m.
        causal_only: If True, return only causal pairs (j <= i) flattened to
            [H, m*(m+1)//2, d_h]. Otherwise return full [H, m, m, d_h].

    Returns:
        Segment-level aggregated weighted value states.
    """
    num_heads, m, _ = attn_weights.shape
    head_dim = v_states.shape[-1]

    # v*_{l(i), j} = A_{l(i), j} * v_j -> [H, m, n, d_h]
    # Keep computation in v_states.dtype (bf16 on GPU) to halve memory, then cast to fp32 for MSE.
    weighted_v = attn_weights.to(v_states.dtype).unsqueeze(-1) * v_states.unsqueeze(1)

    seg_states = torch.zeros(
        (num_heads, m, num_segments, head_dim),
        device=v_states.device,
        dtype=v_states.dtype,
    )
    seg_states.index_add_(dim=2, index=seg_ids, source=weighted_v)

    if not causal_only:
        return seg_states

    tri_i, tri_j = torch.tril_indices(m, num_segments, offset=0, device=v_states.device)
    return seg_states[:, tri_i, tri_j, :]  # [H, m*(m+1)//2, d_h]


def compute_segment_outputs(
    attn_weights: torch.Tensor,
    v_states: torch.Tensor,
) -> torch.Tensor:
    """Compute segment output states o_i = sum_j A_{l(i), j} v_j (Eq. 9) for L_AIM*."""
    return torch.matmul(attn_weights.to(v_states.dtype), v_states)  # [H, m, d_h]


def compute_aim_loss_single(
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    seg_ids_t: torch.Tensor,
    seg_ids_s: torch.Tensor,
    last_tokens_t: torch.Tensor,
    last_tokens_s: torch.Tensor,
    num_segments: int,
    scaling: float,
    objective: Literal["aim", "aim_simplified"] = "aim",
    softcap: Optional[float] = None,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """Compute MATT's AIM (Eq. 10) or simplified AIM* (Eq. 11) MSE loss for one sequence."""
    with torch.no_grad():
        attn_t = compute_segment_attention_weights(
            q_states=q_t,
            k_states=k_t,
            last_tokens=last_tokens_t,
            scaling=scaling,
            softcap=softcap,
            sliding_window=sliding_window,
        )
        if objective == "aim":
            target = compute_segment_weighted_values(
                attn_weights=attn_t,
                v_states=v_t,
                seg_ids=seg_ids_t,
                num_segments=num_segments,
                causal_only=True,
            ).float()
        elif objective == "aim_simplified":
            target = compute_segment_outputs(attn_t, v_t).float()
        else:
            raise ValueError(f"Unknown AIM objective: {objective}")

    attn_s = compute_segment_attention_weights(
        q_states=q_s,
        k_states=k_s,
        last_tokens=last_tokens_s,
        scaling=scaling,
        softcap=softcap,
        sliding_window=sliding_window,
    )
    if objective == "aim":
        pred = compute_segment_weighted_values(
            attn_weights=attn_s,
            v_states=v_s,
            seg_ids=seg_ids_s,
            num_segments=num_segments,
            causal_only=True,
        ).float()
    else:
        pred = compute_segment_outputs(attn_s, v_s).float()

    return F.mse_loss(pred, target)


def compute_aim_loss_batch(
    q_t_batch: torch.Tensor,
    k_t_batch: torch.Tensor,
    v_t_batch: torch.Tensor,
    q_s_batch: torch.Tensor,
    k_s_batch: torch.Tensor,
    v_s_batch: torch.Tensor,
    teacher_seg_ids: list[torch.Tensor],
    student_seg_ids: list[torch.Tensor],
    teacher_last_tokens: list[torch.Tensor],
    student_last_tokens: list[torch.Tensor],
    num_segments_list: list[int],
    scaling: float,
    objective: Literal["aim", "aim_simplified"] = "aim",
    softcap: Optional[float] = None,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """Compute average AIM / AIM* loss over a batch of right-padded sequences."""
    batch_size = q_t_batch.shape[0]
    device = q_s_batch.device
    total_loss = torch.zeros((), device=device, dtype=torch.float32)

    for b in range(batch_size):
        seg_t = teacher_seg_ids[b].to(device, non_blocking=True)
        seg_s = student_seg_ids[b].to(device, non_blocking=True)
        last_t = teacher_last_tokens[b].to(device, non_blocking=True)
        last_s = student_last_tokens[b].to(device, non_blocking=True)
        n_t = seg_t.shape[0]
        n_s = seg_s.shape[0]

        loss_b = compute_aim_loss_single(
            q_t=q_t_batch[b, :, :n_t, :],
            k_t=k_t_batch[b, :, :n_t, :],
            v_t=v_t_batch[b, :, :n_t, :],
            q_s=q_s_batch[b, :, :n_s, :],
            k_s=k_s_batch[b, :, :n_s, :],
            v_s=v_s_batch[b, :, :n_s, :],
            seg_ids_t=seg_t,
            seg_ids_s=seg_s,
            last_tokens_t=last_t,
            last_tokens_s=last_s,
            num_segments=num_segments_list[b],
            scaling=scaling,
            objective=objective,
            softcap=softcap,
            sliding_window=sliding_window,
        )
        total_loss = total_loss + loss_b

    return total_loss / batch_size
