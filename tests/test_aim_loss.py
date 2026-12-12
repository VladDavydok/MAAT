"""Unit tests for AIM / AIM* losses and PartialScaledEmbedding."""

import math
import torch

from src.aim_loss import (
    compute_aim_loss_batch,
    compute_aim_loss_single,
    compute_segment_attention_weights,
    compute_segment_outputs,
    compute_segment_weighted_values,
)
from src.initialization import PartialScaledEmbedding, sparsemax
from src.tokenizer_utils import VocabMapping


def test_segment_weighted_values_sum_equals_segment_outputs():
    """Verify Eq. (6) & (9): sum_k s_{l(i), k} == o_i."""
    torch.manual_seed(0)
    H, n, d_h = 4, 9, 16
    q = torch.randn(H, n, d_h)
    k = torch.randn(H, n, d_h)
    v = torch.randn(H, n, d_h)

    seg_ids = torch.tensor([0, 0, 1, 2, 2, 2, 3, 4, 5], dtype=torch.long)
    last_tokens = torch.tensor([1, 2, 5, 6, 7, 8], dtype=torch.long)
    num_seg = 6

    attn = compute_segment_attention_weights(q, k, last_tokens, scaling=d_h**-0.5)
    seg_states = compute_segment_weighted_values(attn, v, seg_ids, num_seg, causal_only=False)
    outputs = compute_segment_outputs(attn, v)

    # Summing segment weighted values over key segments k must match full output o_i
    summed = seg_states.sum(dim=2)
    assert torch.allclose(summed, outputs, atol=1e-5)

    # Upper triangular entries (k > i) must be strictly zero due to causal masking
    for i in range(num_seg):
        for j in range(i + 1, num_seg):
            assert torch.allclose(seg_states[:, i, j, :], torch.zeros(H, d_h), atol=1e-6)


def test_aim_loss_zero_when_teacher_equals_student():
    """Sanity check: identical teacher & student must produce exactly 0 loss."""
    torch.manual_seed(42)
    B, H, n, d_h = 2, 4, 8, 16
    q = torch.randn(B, H, n, d_h)
    k = torch.randn(B, H, n, d_h)
    v = torch.randn(B, H, n, d_h)

    seg_ids = [torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]) for _ in range(B)]
    last_toks = [torch.tensor([1, 2, 4, 5, 7]) for _ in range(B)]
    num_segs = [5, 5]

    for obj in ("aim", "aim_simplified"):
        loss = compute_aim_loss_batch(
            q, k, v, q, k, v,
            seg_ids, seg_ids, last_toks, last_toks, num_segs,
            scaling=d_h**-0.5,
            objective=obj,
        )
        assert loss.item() < 1e-10


def test_aim_loss_backpropagates_only_to_new_embeddings():
    """Verify PartialScaledEmbedding freezes shared rows and passes gradients to new rows."""
    torch.manual_seed(7)
    vocab_size, dim = 20, 16
    init_w = torch.randn(vocab_size, dim)
    mapping = VocabMapping(
        old_vocab_size=20,
        new_vocab_size=20,
        shared_new_ids=list(range(0, 12)),
        shared_old_ids=list(range(0, 12)),
        new_only_ids=list(range(12, 20)),
    )
    scale = math.sqrt(dim)
    layer = PartialScaledEmbedding(
        init_weight=init_w,
        vocab_mapping=mapping,
        embed_scale=scale,
        freeze_shared=True,
    )

    # Mix shared (0..11) and new (12..19) token IDs
    ids = torch.tensor([[0, 5, 13, 19, 2, 15]])
    out = layer(ids)
    assert torch.allclose(out[0, 0], init_w[0] * scale, atol=1e-5)
    assert torch.allclose(out[0, 2], init_w[13] * scale, atol=1e-5)

    out.sum().backward()
    assert layer.new_weight.grad is not None
    assert layer.shared_weight.grad is None

    # Only touched new tokens (13->idx 1, 15->idx 3, 19->idx 7) should have non-zero grad
    grad_norms = layer.new_weight.grad.abs().sum(dim=-1)
    for local_i in range(8):
        if local_i in (1, 3, 7):
            assert grad_norms[local_i] > 0
        else:
            assert grad_norms[local_i] == 0

    # Check export_full_weight and differentiable_full_weight consistency
    exported = layer.export_full_weight()
    assert torch.allclose(exported, init_w, atol=1e-6)
    diff_full = layer.differentiable_full_weight()
    assert torch.allclose(diff_full, init_w, atol=1e-6)


def test_aim_loss_causal_invariance():
    """Perturbing a future token must not affect earlier segment states."""
    torch.manual_seed(123)
    H, n, d_h = 2, 6, 8
    q = torch.randn(H, n, d_h)
    k = torch.randn(H, n, d_h)
    v = torch.randn(H, n, d_h)
    seg_ids = torch.tensor([0, 0, 1, 2, 2, 3])
    last_toks = torch.tensor([1, 2, 4, 5])

    attn1 = compute_segment_attention_weights(q, k, last_toks, scaling=d_h**-0.5)
    s1 = compute_segment_weighted_values(attn1, v, seg_ids, 4, causal_only=False)

    # Perturb token 5 (belongs to segment 3)
    k2 = k.clone()
    v2 = v.clone()
    k2[:, 5, :] += 100.0
    v2[:, 5, :] -= 50.0
    attn2 = compute_segment_attention_weights(q, k2, last_toks, scaling=d_h**-0.5)
    s2 = compute_segment_weighted_values(attn2, v2, seg_ids, 4, causal_only=False)

    # Segments 0, 1, 2 must be completely unaffected
    assert torch.allclose(s1[:, :3, :3, :], s2[:, :3, :3, :], atol=1e-5)


def test_sparsemax_properties():
    logits = torch.tensor([[1.0, 2.0, 5.0, -3.0]])
    probs = sparsemax(logits, dim=-1)
    assert torch.all(probs >= 0)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)
    assert probs[0, 3].item() == 0.0
