"""Algorithm 1: Offset-Based Segmentation (MATT paper, Appendix B)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

from transformers import PreTrainedTokenizerBase


@dataclass
class AlignedExample:
    """A single text tokenized and segment-aligned for teacher and student."""

    teacher_input_ids: list[int]
    student_input_ids: list[int]
    teacher_seg_ids: list[int]
    student_seg_ids: list[int]
    teacher_last_tokens: list[int]  # l_T(i) for i in 0..m-1
    student_last_tokens: list[int]  # l_T'(i) for i in 0..m-1
    num_segments: int


def offset_based_segmentation(
    teacher_offsets: Sequence[tuple[int, int]],
    student_offsets: Sequence[tuple[int, int]],
) -> tuple[list[int], list[int]]:
    """Algorithm 1 from Appendix B of Model-Aware Tokenizer Transfer.

    Partitions two tokenizations of the same string into minimal shared segments
    such that no segment boundary cuts across any token in either tokenization.

    Args:
        teacher_offsets: List of (start_char, end_char) tuples for teacher tokens.
        student_offsets: List of (start_char, end_char) tuples for student tokens.

    Returns:
        (S_t, S_s): Lists of 0-based segment IDs with lengths equal to
        len(teacher_offsets) and len(student_offsets).
    """
    if not teacher_offsets or not student_offsets:
        return [], []

    q_t = deque(teacher_offsets)
    q_s = deque(student_offsets)

    s_t: list[int] = []
    s_s: list[int] = []
    e = -1  # current segment end char offset
    k = -1  # current segment id

    while q_t or q_s:
        if not q_t:
            s_s.extend([k] * len(q_s))
            break
        if not q_s:
            s_t.extend([k] * len(q_t))
            break

        t_s, t_e = q_t[0]
        s_start, s_end = q_s[0]

        if t_s < e:
            s_t.append(k)
            q_t.popleft()
            if t_e > e:
                e = t_e
        elif s_start < e:
            s_s.append(k)
            q_s.popleft()
            if s_end > e:
                e = s_end
        else:
            k += 1
            s_t.append(k)
            s_s.append(k)
            q_t.popleft()
            q_s.popleft()
            e = max(t_e, s_end)

    return s_t, s_s


def compute_last_token_indices(seg_ids: Sequence[int], num_segments: int) -> list[int]:
    """Compute l_T(i): index of the final token belonging to segment i (Eq. 7)."""
    last_idx = [-1] * num_segments
    for tok_pos, seg_id in enumerate(seg_ids):
        last_idx[seg_id] = tok_pos
    if any(idx < 0 for idx in last_idx):
        raise ValueError("Invalid segmentation: at least one segment has no tokens.")
    return last_idx


def align_text(
    text: str,
    tok_teacher: PreTrainedTokenizerBase,
    tok_student: PreTrainedTokenizerBase,
    max_seq_len: int = 256,
    add_bos: bool = True,
    min_segments: int = 2,
) -> Optional[AlignedExample]:
    """Tokenize `text` with both tokenizers, align segments, and truncate cleanly.

    Truncation always happens on a shared segment boundary so that both teacher
    and student cover the exact same prefix of `text` and stay <= `max_seq_len`.
    When `add_bos=True` and both tokenizers define a BOS token, BOS is placed at
    position 0 as shared segment 0 (preserving Gemma's attention sink alignment).
    """
    if not text or not text.strip():
        return None

    # Pre-slice very long documents for speed (worst-case ~1 char/token, typical 3-6)
    char_budget = max_seq_len * 8
    snippet = text[:char_budget]

    enc_t = tok_teacher(
        snippet,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    enc_s = tok_student(
        snippet,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    ids_t: list[int] = enc_t["input_ids"]
    offs_t: list[tuple[int, int]] = enc_t["offset_mapping"]
    ids_s: list[int] = enc_s["input_ids"]
    offs_s: list[tuple[int, int]] = enc_s["offset_mapping"]

    if not ids_t or not ids_s:
        return None

    seg_t, seg_s = offset_based_segmentation(offs_t, offs_s)
    if not seg_t or not seg_s:
        return None

    # Optional BOS alignment at position 0 (segment 0)
    use_bos = (
        add_bos
        and tok_teacher.bos_token_id is not None
        and tok_student.bos_token_id is not None
    )
    if use_bos:
        ids_t = [tok_teacher.bos_token_id] + ids_t
        ids_s = [tok_student.bos_token_id] + ids_s
        seg_t = [0] + [s + 1 for s in seg_t]
        seg_s = [0] + [s + 1 for s in seg_s]

    total_segments = seg_t[-1] + 1
    if seg_s[-1] + 1 != total_segments:
        return None

    # Find the last segment index whose tokens fit within max_seq_len in BOTH tokenizers
    last_t_all = compute_last_token_indices(seg_t, total_segments)
    last_s_all = compute_last_token_indices(seg_s, total_segments)

    keep_segments = 0
    for seg_i in range(total_segments):
        if last_t_all[seg_i] < max_seq_len and last_s_all[seg_i] < max_seq_len:
            keep_segments = seg_i + 1
        else:
            break

    if keep_segments < min_segments:
        return None

    end_t = last_t_all[keep_segments - 1] + 1
    end_s = last_s_all[keep_segments - 1] + 1

    return AlignedExample(
        teacher_input_ids=ids_t[:end_t],
        student_input_ids=ids_s[:end_s],
        teacher_seg_ids=seg_t[:end_t],
        student_seg_ids=seg_s[:end_s],
        teacher_last_tokens=last_t_all[:keep_segments],
        student_last_tokens=last_s_all[:keep_segments],
        num_segments=keep_segments,
    )
