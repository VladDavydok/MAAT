"""Embedding initialization (Subword Mean & FOCUS) and PartialScaledEmbedding."""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerBase

from .tokenizer_utils import VocabMapping

logger = logging.getLogger(__name__)


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax activation (Martins & Astudillo, 2016) used in FOCUS."""
    z = logits - logits.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    view_shape = [1] * z.ndim
    view_shape[dim] = -1
    k = k.view(*view_shape)

    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (1 + k * z_sorted) > cumsum
    k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau_sum = torch.gather(cumsum, dim, k_z - 1)
    tau = (tau_sum - 1.0) / k_z.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


@torch.no_grad()
def initialize_subword_mean(
    old_embeddings: torch.Tensor,
    tok_old: PreTrainedTokenizerBase,
    tok_new: PreTrainedTokenizerBase,
    vocab_mapping: VocabMapping,
) -> torch.Tensor:
    """Initialize shared tokens by exact copy and new tokens by mean of old subtokens."""
    device = old_embeddings.device
    dtype = old_embeddings.dtype
    hidden_dim = old_embeddings.shape[1]

    old_fp32 = old_embeddings.detach().float().cpu()
    new_weight = torch.empty((vocab_mapping.new_vocab_size, hidden_dim), dtype=torch.float32)

    # Global fallback mean for tokens that cannot be decomposed cleanly
    mean_vec = old_fp32.mean(dim=0)

    # 1. Copy overlapping (shared) token embeddings
    if vocab_mapping.shared_new_ids:
        shared_new = torch.tensor(vocab_mapping.shared_new_ids, dtype=torch.long)
        shared_old = torch.tensor(vocab_mapping.shared_old_ids, dtype=torch.long)
        new_weight[shared_new] = old_fp32[shared_old]

    # 2. Decompose each new token using the old tokenizer
    id_to_new_tok = {idx: tok for tok, idx in tok_new.get_vocab().items()}
    fallback_count = 0

    for new_id in vocab_mapping.new_only_ids:
        tok_str = id_to_new_tok.get(new_id)
        if tok_str is None:
            new_weight[new_id] = mean_vec
            fallback_count += 1
            continue

        decoded = tok_new.convert_tokens_to_string([tok_str])
        if not decoded:
            decoded = tok_str

        old_sub_ids = tok_old.encode(decoded, add_special_tokens=False)
        valid_ids = [i for i in old_sub_ids if 0 <= i < old_fp32.shape[0]]
        if valid_ids:
            new_weight[new_id] = old_fp32[valid_ids].mean(dim=0)
        else:
            new_weight[new_id] = mean_vec
            fallback_count += 1

    if fallback_count > 0:
        logger.info("Subword-mean init used global mean fallback for %d tokens.", fallback_count)

    return new_weight.to(device=device, dtype=dtype)


def _sanitize_token_for_fasttext(tok: str) -> str:
    """Ensure a token contains no ASCII whitespace so FastText treats it as 1 word."""
    return (
        tok.replace(" ", "▁")
        .replace("\t", "<TAB>")
        .replace("\n", "<NL>")
        .replace("\r", "<CR>")
    )


def _train_auxiliary_token_vectors(
    tok_new: PreTrainedTokenizerBase,
    texts: Iterable[str],
    dim: int,
    epochs: int,
    max_docs: int,
) -> dict[int, np.ndarray]:
    """Train auxiliary distributional vectors for new-tokenizer tokens (for FOCUS).

    Tries backends in order:
      1. `fasttext` (original FOCUS FastText skip-gram, if installed)
      2. `gensim.models.FastText` (if gensim is installed)
      3. Pure SciPy/NumPy shifted-PPMI + Truncated SVD co-occurrence embeddings
         (zero C++ build dependencies, works cleanly on Python 3.13+).
    Returns a dict mapping `token_id -> L2-normalized float32 vector`.
    """
    # Collect tokenized ID sequences once (bounded by max_docs & 512 tokens/doc to cap RAM/time)
    token_id_seqs: list[list[int]] = []
    for text in tqdm(texts, desc="Tokenizing corpus for FOCUS", total=max_docs):
        if len(token_id_seqs) >= max_docs:
            break
        if not text or not text.strip():
            continue
        ids = tok_new.encode(text[:4096], add_special_tokens=False)[:512]
        if len(ids) >= 4:
            token_id_seqs.append(ids)

    id_to_tok = {idx: tok for tok, idx in tok_new.get_vocab().items()}

    # Backend 1: official fasttext
    try:
        import fasttext  # type: ignore

        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt", delete=False) as f:
            corpus_path = f.name
            for seq in token_id_seqs:
                line = " ".join(_sanitize_token_for_fasttext(id_to_tok.get(i, str(i))) for i in seq)
                f.write(line + "\n")
        try:
            logger.info("FOCUS backend: fasttext skipgram (%d docs, dim=%d)...", len(token_id_seqs), dim)
            ft = fasttext.train_unsupervised(
                corpus_path,
                model="skipgram",
                dim=dim,
                epoch=epochs,
                minCount=1,
                ws=5,
                neg=5,
                thread=max(os.cpu_count() or 2, 1),
            )
            ft_words = set(ft.get_words())
            vecs: dict[int, np.ndarray] = {}
            for tid, tok_str in id_to_tok.items():
                san = _sanitize_token_for_fasttext(tok_str)
                if san not in ft_words:
                    continue
                v = ft.get_word_vector(san).astype(np.float32)
                n = np.linalg.norm(v)
                if n > 1e-8:
                    vecs[tid] = v / n
            return vecs
        finally:
            if os.path.exists(corpus_path):
                os.remove(corpus_path)
    except ImportError:
        pass

    # Backend 2: gensim FastText
    try:
        from gensim.models import FastText  # type: ignore

        logger.info("FOCUS backend: gensim FastText (%d docs, dim=%d)...", len(token_id_seqs), dim)
        sentences = [
            [_sanitize_token_for_fasttext(id_to_tok.get(i, str(i))) for i in seq]
            for seq in token_id_seqs
        ]
        model = FastText(
            sentences=sentences,
            vector_size=dim,
            window=5,
            min_count=1,
            sg=1,
            epochs=epochs,
            workers=max(os.cpu_count() or 2, 1),
        )
        vecs = {}
        for tid, tok_str in id_to_tok.items():
            san = _sanitize_token_for_fasttext(tok_str)
            if san in model.wv:
                v = model.wv[san].astype(np.float32)
                n = np.linalg.norm(v)
                if n > 1e-8:
                    vecs[tid] = v / n
        return vecs
    except ImportError:
        pass

    # Backend 3: Vectorized NumPy/SciPy PPMI + Truncated SVD (fast & low-RAM on Python 3.13)
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.linalg import svds

    logger.info(
        "FOCUS backend: Vectorized SciPy PPMI+SVD (%d docs, dim=%d)...",
        len(token_id_seqs),
        dim,
    )
    window = 3
    vocab_cap = max(max(id_to_tok.keys(), default=0) + 1, 1)

    # Accumulate sparse co-occurrence matrix in chunks via vectorized NumPy shifts
    unigram = np.zeros(vocab_cap, dtype=np.int64)
    cooc = csr_matrix((vocab_cap, vocab_cap), dtype=np.float32)

    chunk_rows: list[np.ndarray] = []
    chunk_cols: list[np.ndarray] = []
    chunk_pairs = 0

    def _flush_cooc() -> None:
        nonlocal cooc, chunk_pairs
        if not chunk_rows:
            return
        r = np.concatenate(chunk_rows)
        c = np.concatenate(chunk_cols)
        ones = np.ones(len(r), dtype=np.float32)
        chunk_mat = coo_matrix((ones, (r, c)), shape=(vocab_cap, vocab_cap), dtype=np.float32).tocsr()
        cooc = cooc + chunk_mat + chunk_mat.T
        chunk_rows.clear()
        chunk_cols.clear()
        chunk_pairs = 0

    for seq in tqdm(token_id_seqs, desc="Building co-occurrence matrix"):
        arr = np.asarray(seq, dtype=np.int32)
        np.add.at(unigram, arr, 1)
        L = len(arr)
        for offset in range(1, min(window + 1, L)):
            chunk_rows.append(arr[:-offset])
            chunk_cols.append(arr[offset:])
            chunk_pairs += L - offset
        if chunk_pairs >= 5_000_000:
            _flush_cooc()
    _flush_cooc()

    active_ids = np.flatnonzero(unigram >= 2)
    if len(active_ids) < 16:
        return {}

    sub = cooc[active_ids][:, active_ids].tocoo()
    uni_active = unigram[active_ids].astype(np.float64)
    total_uni = float(uni_active.sum())
    total_pairs = float(sub.data.sum())

    # Filter rare co-occurrences (count >= 2) and compute Positive PMI in vectorized NumPy
    keep = sub.data >= 2.0
    r_idx = sub.row[keep]
    c_idx = sub.col[keep]
    c_uv = sub.data[keep].astype(np.float64)

    pmi = np.log((c_uv * total_uni * total_uni) / (uni_active[r_idx] * uni_active[c_idx] * max(total_pairs, 1.0)) + 1e-12)
    pos = pmi > 0.0
    n_vocab = len(active_ids)
    mat = csr_matrix((pmi[pos].astype(np.float32), (r_idx[pos], c_idx[pos])), shape=(n_vocab, n_vocab), dtype=np.float32)

    logger.info("Running Truncated SVD on %dx%d PPMI matrix (nnz=%d)...", n_vocab, n_vocab, mat.nnz)
    k_svd = min(dim, n_vocab - 2)
    u_mat, s_vals, _ = svds(mat, k=k_svd)
    embs = u_mat * np.sqrt(np.maximum(s_vals, 0.0))[None, :]
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    embs[valid] = embs[valid] / norms[valid]

    return {int(active_ids[r]): embs[r].astype(np.float32) for r in range(n_vocab) if valid[r]}


@torch.no_grad()
def initialize_focus(
    old_embeddings: torch.Tensor,
    tok_old: PreTrainedTokenizerBase,
    tok_new: PreTrainedTokenizerBase,
    vocab_mapping: VocabMapping,
    texts: Iterable[str],
    fasttext_dim: int = 100,
    fasttext_epochs: int = 3,
    top_k: int = 128,
    temperature: float = 0.1,
    max_docs: int = 200_000,
) -> torch.Tensor:
    """FOCUS embedding initialization (Dobler & de Melo, EMNLP 2023).

    Trains auxiliary token embeddings on target-language text tokenized with
    `tok_new`, computes cosine similarity between each new token and overlapping
    tokens, and forms sparsemax-weighted combinations of the overlapping original
    embeddings. Falls back to subword mean for unseen tokens.
    """
    # Start from subword_mean so every token has a strong fallback
    new_weight = initialize_subword_mean(
        old_embeddings, tok_old, tok_new, vocab_mapping
    ).float().cpu()

    old_fp32 = old_embeddings.detach().float().cpu()

    # 1. Train auxiliary distributional vectors (FastText / gensim / PPMI+SVD)
    aux_vecs = _train_auxiliary_token_vectors(
        tok_new=tok_new,
        texts=texts,
        dim=fasttext_dim,
        epochs=fasttext_epochs,
        max_docs=max_docs,
    )

    # 2. Collect normalized auxiliary vectors for overlapping (shared) tokens
    shared_ft_vecs = []
    shared_old_embs = []
    for new_id, old_id in zip(vocab_mapping.shared_new_ids, vocab_mapping.shared_old_ids):
        vec = aux_vecs.get(new_id)
        if vec is None:
            continue
        shared_ft_vecs.append(vec)
        shared_old_embs.append(old_fp32[old_id])

    if len(shared_ft_vecs) < 16:
        logger.warning(
            "Only %d overlapping tokens found in auxiliary vocabulary; falling back to subword_mean.",
            len(shared_ft_vecs),
        )
        return new_weight.to(device=old_embeddings.device, dtype=old_embeddings.dtype)

    device_calc = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared_ft_mat = torch.tensor(np.stack(shared_ft_vecs), dtype=torch.float32, device=device_calc)  # [S, d_ft]
    shared_old_mat = torch.stack(shared_old_embs).to(device=device_calc)  # [S, D]

    # 3. Compute FOCUS weighted combinations in batches for new-only tokens
    batch_ids = []
    batch_vecs = []
    updated = 0

    def _flush_batch() -> None:
        nonlocal updated
        if not batch_ids:
            return
        q_mat = torch.tensor(np.stack(batch_vecs), dtype=torch.float32, device=device_calc)  # [B, d_ft]
        sims = q_mat @ shared_ft_mat.T  # [B, S]
        k_eff = min(top_k, sims.shape[1])
        top_vals, top_idx = torch.topk(sims, k=k_eff, dim=-1)
        weights = sparsemax(top_vals / temperature, dim=-1)  # [B, k_eff]
        selected_embs = shared_old_mat[top_idx]  # [B, k_eff, D]
        combined = torch.einsum("bk,bkd->bd", weights, selected_embs).cpu()
        for row_idx, nid in enumerate(batch_ids):
            new_weight[nid] = combined[row_idx]
        updated += len(batch_ids)
        batch_ids.clear()
        batch_vecs.clear()

    for new_id in tqdm(vocab_mapping.new_only_ids, desc="Computing FOCUS embeddings"):
        vec = aux_vecs.get(new_id)
        if vec is None:
            continue
        batch_ids.append(new_id)
        batch_vecs.append(vec)
        if len(batch_ids) >= 512:
            _flush_batch()
    _flush_batch()

    logger.info(
        "FOCUS initialized %d / %d new tokens using %d overlapping anchors.",
        updated,
        len(vocab_mapping.new_only_ids),
        len(shared_ft_vecs),
    )
    return new_weight.to(device=old_embeddings.device, dtype=old_embeddings.dtype)


class PartialScaledEmbedding(nn.Module):
    """Embedding layer that optionally freezes overlapping tokens and trains only new ones.

    Preserves Gemma 3's `embed_scale = sqrt(hidden_size)` and zeroing of `padding_idx`.
    When `freeze_shared=True`, shared token rows are stored as a non-trainable buffer
    so AdamW allocates optimizer state ONLY for the new tokens.
    """

    def __init__(
        self,
        init_weight: torch.Tensor,
        vocab_mapping: VocabMapping,
        embed_scale: float = 1.0,
        padding_idx: Optional[int] = None,
        freeze_shared: bool = True,
    ) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = init_weight.shape
        self.embed_scale = float(embed_scale)
        self.padding_idx = padding_idx
        self.freeze_shared = freeze_shared

        if not freeze_shared or vocab_mapping.num_shared == 0:
            self.full_weight = nn.Parameter(init_weight.detach().clone())
            self.register_buffer("shared_weight", None)
            self.new_weight = None
            self.register_buffer("is_new", None)
            self.register_buffer("local_idx", None)
        else:
            shared_ids = torch.tensor(vocab_mapping.shared_new_ids, dtype=torch.long)
            new_ids = torch.tensor(vocab_mapping.new_only_ids, dtype=torch.long)

            is_new = torch.zeros(self.num_embeddings, dtype=torch.bool)
            is_new[new_ids] = True

            local_idx = torch.zeros(self.num_embeddings, dtype=torch.long)
            local_idx[shared_ids] = torch.arange(len(shared_ids), dtype=torch.long)
            local_idx[new_ids] = torch.arange(len(new_ids), dtype=torch.long)

            self.full_weight = None
            self.register_buffer("shared_weight", init_weight[shared_ids].detach().clone())
            self.new_weight = nn.Parameter(init_weight[new_ids].detach().clone())
            self.register_buffer("is_new", is_new)
            self.register_buffer("local_idx", local_idx)
            self.register_buffer("shared_ids", shared_ids)
            self.register_buffer("new_ids", new_ids)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.full_weight is not None:
            emb = F.embedding(input_ids, self.full_weight, padding_idx=self.padding_idx)
        else:
            mask_new = self.is_new[input_ids]
            l_idx = self.local_idx[input_ids]
            shared_idx = torch.where(mask_new, torch.zeros_like(l_idx), l_idx)
            new_idx = torch.where(mask_new, l_idx, torch.zeros_like(l_idx))

            # Handle edge case where there are 0 new tokens
            if self.new_weight.shape[0] == 0:
                emb = F.embedding(shared_idx, self.shared_weight)
            else:
                shared_emb = F.embedding(shared_idx, self.shared_weight)
                new_emb = F.embedding(new_idx, self.new_weight)
                emb = torch.where(mask_new.unsqueeze(-1), new_emb, shared_emb)

            if self.padding_idx is not None:
                pad_mask = (input_ids == self.padding_idx).unsqueeze(-1)
                emb = emb.masked_fill(pad_mask, 0.0)

        if self.embed_scale != 1.0:
            emb = emb * self.embed_scale
        return emb

    def differentiable_full_weight(self) -> torch.Tensor:
        """Reconstruct [vocab_size, hidden_dim] while keeping gradients flowing into `new_weight`."""
        if self.full_weight is not None:
            return self.full_weight

        full = torch.zeros(
            (self.num_embeddings, self.embedding_dim),
            device=self.shared_weight.device,
            dtype=self.shared_weight.dtype,
        )
        full = full.index_copy(0, self.shared_ids, self.shared_weight)
        if self.new_weight.shape[0] > 0:
            full = full.index_copy(0, self.new_ids, self.new_weight)
        return full

    @torch.no_grad()
    def export_full_weight(self) -> torch.Tensor:
        """Reconstruct the complete [vocab_size, hidden_dim] embedding matrix."""
        return self.differentiable_full_weight().detach().clone()

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
