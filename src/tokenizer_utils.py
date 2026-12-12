"""Tokenizer loading, vocabulary overlap mapping, and compression rate utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass
class VocabMapping:
    """Mapping between original (teacher) and target (student) tokenizers."""

    old_vocab_size: int
    new_vocab_size: int
    shared_new_ids: list[int]
    shared_old_ids: list[int]
    new_only_ids: list[int]

    @property
    def num_shared(self) -> int:
        return len(self.shared_new_ids)

    @property
    def num_new(self) -> int:
        return len(self.new_only_ids)

    def summary(self) -> str:
        pct_shared = 100.0 * self.num_shared / max(self.new_vocab_size, 1)
        pct_new = 100.0 * self.num_new / max(self.new_vocab_size, 1)
        return (
            f"Old vocab: {self.old_vocab_size:,} | New vocab: {self.new_vocab_size:,} | "
            f"Shared: {self.num_shared:,} ({pct_shared:.1f}%) | "
            f"New-only: {self.num_new:,} ({pct_new:.1f}%)"
        )


def load_tokenizers(
    base_model_id: str,
    target_tokenizer_id: str,
    hf_token: Optional[str] = None,
) -> tuple[PreTrainedTokenizerBase, PreTrainedTokenizerBase]:
    """Load teacher and student fast tokenizers (required for offset_mapping)."""
    tok_teacher = AutoTokenizer.from_pretrained(
        base_model_id,
        use_fast=True,
        token=hf_token,
    )
    tok_student = AutoTokenizer.from_pretrained(
        target_tokenizer_id,
        use_fast=True,
        token=hf_token,
    )

    if not tok_teacher.is_fast:
        raise ValueError(f"Teacher tokenizer ({base_model_id}) is not a fast tokenizer.")
    if not tok_student.is_fast:
        raise ValueError(f"Student tokenizer ({target_tokenizer_id}) is not a fast tokenizer.")

    return tok_teacher, tok_student


def compute_vocab_overlap(
    tok_old: PreTrainedTokenizerBase,
    tok_new: PreTrainedTokenizerBase,
    target_num_embeddings: Optional[int] = None,
) -> VocabMapping:
    """Match tokens by exact token string between old and new vocabularies.

    Args:
        tok_old: Original (teacher) tokenizer.
        tok_new: Replacement or extended (student) tokenizer.
        target_num_embeddings: Optional embedding matrix row count (e.g. padded to
            multiple of 64 as in Gemma 3). Any extra unused rows beyond len(tok_new)
            are treated as shared with the corresponding old index if in bounds,
            else as new-only.
    """
    old_vocab: dict[str, int] = tok_old.get_vocab()
    new_vocab: dict[str, int] = tok_new.get_vocab()

    old_vocab_size = len(old_vocab)
    new_len = max(max(new_vocab.values(), default=-1) + 1, len(new_vocab))
    total_new_rows = max(new_len, target_num_embeddings or 0)

    # Invert new_vocab: id -> token_str
    id_to_new_token: dict[int, str] = {idx: tok for tok, idx in new_vocab.items()}

    shared_new_ids: list[int] = []
    shared_old_ids: list[int] = []
    new_only_ids: list[int] = []

    for new_id in range(total_new_rows):
        tok_str = id_to_new_token.get(new_id)
        if tok_str is not None and tok_str in old_vocab:
            shared_new_ids.append(new_id)
            shared_old_ids.append(old_vocab[tok_str])
        elif tok_str is None and new_id < old_vocab_size:
            # Unused padding slot beyond tokenizer vocab but within embedding matrix
            shared_new_ids.append(new_id)
            shared_old_ids.append(new_id)
        else:
            new_only_ids.append(new_id)

    return VocabMapping(
        old_vocab_size=old_vocab_size,
        new_vocab_size=total_new_rows,
        shared_new_ids=shared_new_ids,
        shared_old_ids=shared_old_ids,
        new_only_ids=new_only_ids,
    )


def measure_compression_rate(
    tokenizer: PreTrainedTokenizerBase,
    texts: Iterable[str],
) -> dict[str, float]:
    """Compute average characters per token (higher = better compression).

    Matches the definition in Tables 3, 8, and 11 of the MATT paper.
    """
    total_chars = 0
    total_tokens = 0
    num_docs = 0

    for text in texts:
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        total_chars += len(text)
        total_tokens += len(ids)
        num_docs += 1

    chars_per_token = total_chars / max(total_tokens, 1)
    tokens_per_doc = total_tokens / max(num_docs, 1)

    return {
        "chars_per_token": chars_per_token,
        "tokens_per_doc": tokens_per_doc,
        "total_chars": float(total_chars),
        "total_tokens": float(total_tokens),
        "num_docs": float(num_docs),
    }
