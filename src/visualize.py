"""Visualization helpers for the MATT exam report (Figures 1, 3, 5 equivalents)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import PreTrainedTokenizerBase

from .segmentation import align_text


def plot_segment_alignment_matrices(
    text: str,
    tok_teacher: PreTrainedTokenizerBase,
    tok_student: PreTrainedTokenizerBase,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize causal segment-pair alignment matrices (Figure 5 / Appendix K of the paper)."""
    aligned = align_text(text, tok_teacher, tok_student, max_seq_len=64, add_bos=False, min_segments=1)
    if aligned is None:
        raise ValueError("Could not align the provided sample text.")

    t_toks = [tok_teacher.convert_ids_to_tokens(i) for i in aligned.teacher_input_ids]
    s_toks = [tok_student.convert_ids_to_tokens(i) for i in aligned.student_input_ids]

    def _build_pair_grid(seg_ids: list[int], last_tokens: list[int]) -> np.ndarray:
        n = len(seg_ids)
        grid = np.full((n, n), np.nan)
        pair_num = 0
        for seg_i, q_pos in enumerate(last_tokens):
            for seg_j in range(seg_i + 1):
                pair_num += 1
                for k_pos, k_seg in enumerate(seg_ids):
                    if k_seg == seg_j and k_pos <= q_pos:
                        grid[q_pos, k_pos] = pair_num
        return grid

    grid_t = _build_pair_grid(aligned.teacher_seg_ids, aligned.teacher_last_tokens)
    grid_s = _build_pair_grid(aligned.student_seg_ids, aligned.student_last_tokens)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, grid, toks, title in [
        (axes[0], grid_t, t_toks, f"Teacher ({len(t_toks)} tokens, {aligned.num_segments} segments)"),
        (axes[1], grid_s, s_toks, f"Student ({len(s_toks)} tokens, {aligned.num_segments} segments)"),
    ]:
        cmap = plt.cm.get_cmap("tab20").copy()
        cmap.set_bad(color="#f0f0f0")
        ax.imshow(grid, cmap=cmap, interpolation="nearest")
        ax.set_xticks(range(len(toks)))
        ax.set_yticks(range(len(toks)))
        ax.set_xticklabels(toks, rotation=90, fontsize=8)
        ax.set_yticklabels(toks, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                if not np.isnan(grid[r, c]):
                    ax.text(c, r, str(int(grid[r, c])), ha="center", va="center", fontsize=6, color="black")

    fig.suptitle(f"AIM Segment-Pair Alignment (Fig. 5): \"{text}\"", fontsize=12)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_training_curves(
    log_csv_paths: dict[str, str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot AIM / AIM* training loss vs tokens seen."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, path in log_csv_paths.items():
        df = pd.read_csv(path)
        loss_col = "loss" if "loss" in df.columns else "ce_loss"
        ax.plot(df["tokens_seen"] / 1e6, df[loss_col], label=label, linewidth=2)
    ax.set_xlabel("Training Tokens (millions)")
    ax.set_ylabel("Training Loss")
    ax.set_title("MATT Training Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def build_summary_table(eval_json_paths: list[str]) -> pd.DataFrame:
    """Aggregate evaluation JSON reports into a paper-style comparison table."""
    rows = []
    for p in eval_json_paths:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)

        lm_res = d.get("lm_eval", {})
        belebele = None
        gmmlu = None
        if "belebele_ukr_Cyrl" in lm_res and isinstance(lm_res["belebele_ukr_Cyrl"], dict):
            belebele = lm_res["belebele_ukr_Cyrl"].get("acc,none", lm_res["belebele_ukr_Cyrl"].get("acc_norm,none"))
        if "global_mmlu_full_uk" in lm_res and isinstance(lm_res["global_mmlu_full_uk"], dict):
            gmmlu = lm_res["global_mmlu_full_uk"].get("acc,none", lm_res["global_mmlu_full_uk"].get("acc_norm,none"))
        else:
            for task_key, metrics in lm_res.items():
                if not isinstance(metrics, dict):
                    continue
                if belebele is None and "belebele" in task_key:
                    belebele = metrics.get("acc,none", metrics.get("acc_norm,none"))
                elif gmmlu is None and "mmlu" in task_key:
                    gmmlu = metrics.get("acc,none", metrics.get("acc_norm,none"))

        rows.append(
            {
                "Model": d.get("name"),
                "Chars/Tok": round(d.get("compression", {}).get("chars_per_token", 0.0), 2),
                "Chars/s": round(d.get("speed", {}).get("chars_per_sec", 0.0), 1),
                "BPB (↓)": round(d.get("bpb", {}).get("bits_per_byte", 0.0), 4),
                "Belebele (%)": round(belebele * 100, 2) if belebele is not None else None,
                "Global MMLU Lite (%)": round(gmmlu * 100, 2) if gmmlu is not None else None,
                "FLORES en→uk": round(d.get("flores", {}).get("flores_en_uk_bleu", 0.0), 2)
                if "flores" in d
                else None,
                "FLORES uk→en": round(d.get("flores", {}).get("flores_uk_en_bleu", 0.0), 2)
                if "flores" in d
                else None,
            }
        )
    return pd.DataFrame(rows)
