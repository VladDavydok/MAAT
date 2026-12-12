"""Matched-budget Frozen-Body Next Token Prediction (NTP) baseline (MATT Section 4.1)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import BackgroundPrefetcher, NTPStreamingDataset
from .initialization import PartialScaledEmbedding, initialize_subword_mean
from .model_wrapper import load_base_text_model
from .tokenizer_utils import compute_vocab_overlap, load_tokenizers
from .train import resolve_dtype, save_embedding_checkpoint, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logger = logging.getLogger("matt.train_ntp")


def run_ntp_baseline(
    cfg: dict[str, Any],
    init_checkpoint: Optional[str] = None,
    max_wall_minutes: Optional[float] = None,
    hf_token: Optional[str] = None,
) -> Path:
    set_seed(int(cfg["training"].get("seed", 42)))
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(cfg["model"].get("dtype", "bfloat16"))

    ntp_cfg = cfg["ntp_baseline"]
    output_dir = Path(ntp_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    base_model_id = cfg["model"]["base_model_id"]
    target_tok_id = cfg["model"]["target_tokenizer_id"]
    tok_teacher, tok_student = load_tokenizers(base_model_id, target_tok_id, hf_token=hf_token)

    # Full text model (all layers frozen) required for NTP objective
    text_model, old_embed_weight, embed_scale, padding_idx = load_base_text_model(
        base_model_id=base_model_id,
        dtype=dtype,
        hf_token=hf_token,
        device=device,
    )
    for p in text_model.parameters():
        p.requires_grad = False

    vocab_mapping = compute_vocab_overlap(
        tok_old=tok_teacher,
        tok_new=tok_student,
        target_num_embeddings=old_embed_weight.shape[0],
    )

    if init_checkpoint and os.path.exists(init_checkpoint):
        logger.info("Loading initial embeddings from %s", init_checkpoint)
        ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        init_weight = (ckpt["embed_weight"] if isinstance(ckpt, dict) else ckpt).to(
            device=device, dtype=dtype
        )
    else:
        logger.warning("No init_checkpoint supplied; falling back to subword_mean init for NTP.")
        init_weight = initialize_subword_mean(
            old_embed_weight, tok_teacher, tok_student, vocab_mapping
        ).to(device=device, dtype=dtype)

    freeze_shared = bool(cfg["initialization"].get("freeze_shared_embeddings", True))
    student_embed = PartialScaledEmbedding(
        init_weight=init_weight,
        vocab_mapping=vocab_mapping,
        embed_scale=embed_scale,
        padding_idx=padding_idx,
        freeze_shared=freeze_shared,
    ).to(device=device, dtype=dtype)
    text_model.embed_tokens = student_embed

    # Enable gradient checkpointing only on smaller GPUs (< 32 GB VRAM)
    if torch.cuda.is_available():
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_vram_gb < 32.0 and hasattr(text_model, "gradient_checkpointing_enable"):
            text_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    val_docs_n = int(cfg["data"].get("val_documents", 500))
    dataset = NTPStreamingDataset(
        dataset_id=cfg["data"]["dataset_id"],
        tokenizer=tok_student,
        split=cfg["data"].get("dataset_split", "train"),
        subset=cfg["data"].get("dataset_subset"),
        text_column=cfg["data"].get("text_column", "text"),
        max_seq_len=int(ntp_cfg.get("max_seq_len", 256)),
        skip_docs=val_docs_n,
        hf_token=hf_token,
    )
    batch_size = int(ntp_cfg.get("batch_size", 8))
    grad_accum = int(ntp_cfg.get("grad_accum_steps", 2))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)

    trainable_params = [p for p in student_embed.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(ntp_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(ntp_cfg.get("weight_decay", 0.0)),
    )

    target_tokens = int(ntp_cfg.get("target_tokens", cfg["data"]["target_tokens"]))
    wall_limit = (
        max_wall_minutes
        if max_wall_minutes is not None
        else float(ntp_cfg.get("max_wall_time_minutes", 120))
    )
    log_every = int(cfg["training"].get("log_every_steps", 50))
    max_grad_norm = float(cfg["training"].get("max_grad_norm", 1.0))

    log_csv_path = output_dir / "train_log.csv"
    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["opt_step", "tokens_seen", "ce_loss", "elapsed_sec", "tok_per_sec", "peak_vram_gb"])

    tokens_seen = 0
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    running_count = 0
    start_time = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc="NTP Baseline (frozen body)")
    optimizer.zero_grad(set_to_none=True)

    for input_ids in BackgroundPrefetcher(loader, max_prefetch=16):
        input_ids = input_ids.to(device, non_blocking=True)
        outputs = text_model(input_ids=input_ids, use_cache=False)
        hidden = outputs.last_hidden_state  # [B, L, D]

        # Tied LM head projection using the differentiable full weight matrix
        lm_weight = student_embed.differentiable_full_weight()
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        # Chunked cross-entropy over sequence dimension to avoid large fp32 logit spikes
        flat_h = shift_hidden.view(-1, shift_hidden.shape[-1])
        flat_y = shift_labels.view(-1)
        logits = F.linear(flat_h, lm_weight)
        loss = F.cross_entropy(logits.float(), flat_y)

        (loss / grad_accum).backward()
        running_loss += float(loss.item())
        running_count += 1
        micro_step += 1
        batch_tokens = int(input_ids.numel())
        tokens_seen += batch_tokens
        pbar.update(batch_tokens)

        if micro_step % grad_accum == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % log_every == 0:
                elapsed = time.time() - start_time
                avg_loss = running_loss / max(running_count, 1)
                tok_s = tokens_seen / max(elapsed, 1e-6)
                peak_vram = (
                    torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                )
                pbar.set_postfix(ce=f"{avg_loss:.4f}", tok_s=f"{tok_s:.0f}", vram=f"{peak_vram:.1f}G")
                with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [opt_step, tokens_seen, f"{avg_loss:.6f}", f"{elapsed:.1f}", f"{tok_s:.1f}", f"{peak_vram:.2f}"]
                    )
                running_loss = 0.0
                running_count = 0

        elapsed_min = (time.time() - start_time) / 60.0
        if tokens_seen >= target_tokens or elapsed_min >= wall_limit:
            logger.info("Stopping NTP baseline (tokens=%d, elapsed=%.1f min).", tokens_seen, elapsed_min)
            break

    pbar.close()
    total_elapsed = time.time() - start_time
    final_path = output_dir / "final_embed.pt"
    summary = {
        "method": "ntp_frozen_body",
        "freeze_shared": freeze_shared,
        "tokens_seen": tokens_seen,
        "opt_steps": opt_step,
        "elapsed_sec": total_elapsed,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0,
        "base_model_id": base_model_id,
        "target_tokenizer_id": target_tok_id,
    }
    save_embedding_checkpoint(final_path, student_embed, meta=summary)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return final_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Frozen-Body NTP baseline.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--init-checkpoint", type=str, default=None)
    p.add_argument("--target-tokens", type=int, default=None)
    p.add_argument("--max-wall-minutes", type=float, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.target_tokens is not None:
        cfg["ntp_baseline"]["target_tokens"] = args.target_tokens
    if args.output_dir is not None:
        cfg["ntp_baseline"]["output_dir"] = args.output_dir

    run_ntp_baseline(
        cfg=cfg,
        init_checkpoint=args.init_checkpoint,
        max_wall_minutes=args.max_wall_minutes,
    )


if __name__ == "__main__":
    main()
