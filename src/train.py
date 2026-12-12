"""Main MATT (Model-Aware Tokenizer Transfer) training script."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .aim_loss import compute_aim_loss_batch
from .data import BackgroundPrefetcher, MATTStreamingDataset, make_matt_collate_fn, stream_text_corpus
from .initialization import (
    PartialScaledEmbedding,
    initialize_focus,
    initialize_subword_mean,
)
from .model_wrapper import TruncatedAIMModel, load_base_text_model
from .tokenizer_utils import compute_vocab_overlap, load_tokenizers, measure_compression_rate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logger = logging.getLogger("matt.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name.lower() not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name.lower()]


def save_embedding_checkpoint(
    path: Path,
    student_embed: PartialScaledEmbedding,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embed_weight": student_embed.export_full_weight().cpu(),
        "meta": meta,
    }
    torch.save(payload, path)
    logger.info("Saved embedding checkpoint to %s (%.1f MB)", path, path.stat().st_size / 1e6)


def build_lr_lambda(warmup_steps: int, total_steps: int, scheduler_type: str):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if scheduler_type == "cosine" and total_steps > warmup_steps:
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0

    return lr_lambda


def run_training(
    cfg: dict[str, Any],
    init_checkpoint: Optional[str] = None,
    max_wall_minutes: Optional[float] = None,
    hf_token: Optional[str] = None,
) -> Path:
    set_seed(int(cfg["training"].get("seed", 42)))
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = resolve_dtype(cfg["model"].get("dtype", "bfloat16"))
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    output_dir = Path(cfg["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load tokenizers & inspect vocabulary overlap
    base_model_id = cfg["model"]["base_model_id"]
    target_tok_id = cfg["model"]["target_tokenizer_id"]
    tok_teacher, tok_student = load_tokenizers(base_model_id, target_tok_id, hf_token=hf_token)

    # 2. Load truncated text backbone (vision tower dropped immediately)
    text_model, old_embed_weight, embed_scale, padding_idx = load_base_text_model(
        base_model_id=base_model_id,
        dtype=dtype,
        hf_token=hf_token,
        device=device,
    )

    vocab_mapping = compute_vocab_overlap(
        tok_old=tok_teacher,
        tok_new=tok_student,
        target_num_embeddings=old_embed_weight.shape[0],
    )
    logger.info("Vocab mapping: %s", vocab_mapping.summary())

    # 3. Measure compression rate on held-out validation documents (first val_documents of stream)
    val_docs_n = int(cfg["data"].get("val_documents", 500))
    val_texts = []
    for text in stream_text_corpus(
        dataset_id=cfg["data"]["dataset_id"],
        split=cfg["data"].get("dataset_split", "train"),
        subset=cfg["data"].get("dataset_subset"),
        text_column=cfg["data"].get("text_column", "text"),
        skip_docs=0,
        hf_token=hf_token,
    ):
        val_texts.append(text)
        if len(val_texts) >= val_docs_n:
            break

    comp_old = measure_compression_rate(tok_teacher, val_texts)
    comp_new = measure_compression_rate(tok_student, val_texts)
    logger.info(
        "Compression rate (chars/tok): teacher=%.3f -> student=%.3f (%.2fx)",
        comp_old["chars_per_token"],
        comp_new["chars_per_token"],
        comp_new["chars_per_token"] / max(comp_old["chars_per_token"], 1e-6),
    )

    # 4. Initialize student embeddings (or load cached FOCUS/SubwordMean init)
    if init_checkpoint and os.path.exists(init_checkpoint):
        logger.info("Loading initial embeddings from %s", init_checkpoint)
        ckpt = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        init_weight = (ckpt["embed_weight"] if isinstance(ckpt, dict) else ckpt).to(
            device=device, dtype=dtype
        )
    else:
        init_method = cfg["initialization"].get("method", "focus").lower()
        if init_method == "focus":
            ft_texts = stream_text_corpus(
                dataset_id=cfg["data"]["dataset_id"],
                split=cfg["data"].get("dataset_split", "train"),
                subset=cfg["data"].get("dataset_subset"),
                text_column=cfg["data"].get("text_column", "text"),
                skip_docs=val_docs_n,
                hf_token=hf_token,
            )
            init_weight = initialize_focus(
                old_embeddings=old_embed_weight,
                tok_old=tok_teacher,
                tok_new=tok_student,
                vocab_mapping=vocab_mapping,
                texts=ft_texts,
                fasttext_dim=int(cfg["initialization"].get("fasttext_dim", 100)),
                fasttext_epochs=int(cfg["initialization"].get("fasttext_epochs", 3)),
                max_docs=int(cfg["initialization"].get("fasttext_docs", 200_000)),
            ).to(device=device, dtype=dtype)
        elif init_method == "subword_mean":
            init_weight = initialize_subword_mean(
                old_embeddings=old_embed_weight,
                tok_old=tok_teacher,
                tok_new=tok_student,
                vocab_mapping=vocab_mapping,
            ).to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unknown initialization method: {init_method}")

    freeze_shared = bool(cfg["initialization"].get("freeze_shared_embeddings", True))
    student_embed = PartialScaledEmbedding(
        init_weight=init_weight,
        vocab_mapping=vocab_mapping,
        embed_scale=embed_scale,
        padding_idx=padding_idx,
        freeze_shared=freeze_shared,
    ).to(device=device, dtype=dtype)

    # Save initialization checkpoint (step 0) so baselines (FOCUS, NTP, ablations) share exact init
    init_save_path = output_dir / "init_embed.pt"
    if not init_save_path.exists():
        save_embedding_checkpoint(
            init_save_path,
            student_embed,
            meta={
                "stage": "init",
                "init_method": cfg["initialization"].get("method", "focus"),
                "base_model_id": base_model_id,
                "target_tokenizer_id": target_tok_id,
                "compression_teacher": comp_old["chars_per_token"],
                "compression_student": comp_new["chars_per_token"],
            },
        )

    logger.info(
        "Trainable embedding params: %s (freeze_shared=%s)",
        f"{student_embed.trainable_parameter_count():,}",
        freeze_shared,
    )

    # 5. Build TruncatedAIMModel
    target_layer = int(cfg["model"]["target_layer"])
    aim_model = TruncatedAIMModel(
        text_model=text_model,
        student_embed=student_embed,
        target_layer=target_layer,
    )

    # 6. DataLoader (skip validation docs to avoid leakage)
    pad_t = tok_teacher.pad_token_id if tok_teacher.pad_token_id is not None else 0
    pad_s = tok_student.pad_token_id if tok_student.pad_token_id is not None else 0
    dataset = MATTStreamingDataset(
        dataset_id=cfg["data"]["dataset_id"],
        tok_teacher=tok_teacher,
        tok_student=tok_student,
        split=cfg["data"].get("dataset_split", "train"),
        subset=cfg["data"].get("dataset_subset"),
        text_column=cfg["data"].get("text_column", "text"),
        max_seq_len=int(cfg["data"].get("max_seq_len", 256)),
        min_segments=int(cfg["data"].get("min_segments", 8)),
        skip_docs=val_docs_n,
        hf_token=hf_token,
    )
    batch_size = int(cfg["training"]["batch_size"])
    grad_accum = int(cfg["training"].get("grad_accum_steps", 1))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=make_matt_collate_fn(pad_t, pad_s),
        num_workers=0,
    )

    # 7. Optimizer & scheduler (Section 3.5: AdamW, lr=1e-4, weight_decay=0)
    lr = float(cfg["training"].get("learning_rate", 1e-4))
    wd = float(cfg["training"].get("weight_decay", 0.0))
    trainable_params = [p for p in student_embed.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)

    target_tokens = int(cfg["data"]["target_tokens"])
    approx_tokens_per_opt_step = batch_size * grad_accum * int(cfg["data"].get("max_seq_len", 256)) * 0.75
    est_total_steps = max(1, int(target_tokens / max(approx_tokens_per_opt_step, 1)))
    warmup_steps = int(cfg["training"].get("warmup_steps", 0))
    sched_type = cfg["training"].get("lr_scheduler", "constant")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(warmup_steps, est_total_steps, sched_type)
    )

    objective = cfg["training"].get("objective", "aim")
    max_grad_norm = float(cfg["training"].get("max_grad_norm", 1.0))
    log_every = int(cfg["training"].get("log_every_steps", 50))
    save_every_tokens = int(cfg["training"].get("save_every_tokens", 10_000_000))

    log_csv_path = output_dir / "train_log.csv"
    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["opt_step", "tokens_seen", "loss", "lr", "elapsed_sec", "tok_per_sec", "peak_vram_gb"])

    # 8. Training loop
    tokens_seen = 0
    opt_step = 0
    micro_step = 0
    next_save_tokens = save_every_tokens
    running_loss = 0.0
    running_count = 0
    start_time = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=f"MATT ({objective}, L{target_layer})")
    optimizer.zero_grad(set_to_none=True)

    for batch in BackgroundPrefetcher(loader, max_prefetch=16):
        t_ids = batch["teacher_input_ids"].to(device, non_blocking=True)
        t_mask = batch["teacher_attention_mask"].to(device, non_blocking=True)
        s_ids = batch["student_input_ids"].to(device, non_blocking=True)
        s_mask = batch["student_attention_mask"].to(device, non_blocking=True)

        q_t, k_t, v_t = aim_model.forward_teacher(t_ids, t_mask)
        q_s, k_s, v_s = aim_model.forward_student(s_ids, s_mask)

        loss = compute_aim_loss_batch(
            q_t_batch=q_t,
            k_t_batch=k_t,
            v_t_batch=v_t,
            q_s_batch=q_s,
            k_s_batch=k_s,
            v_s_batch=v_s,
            teacher_seg_ids=batch["teacher_seg_ids"],
            student_seg_ids=batch["student_seg_ids"],
            teacher_last_tokens=batch["teacher_last_tokens"],
            student_last_tokens=batch["student_last_tokens"],
            num_segments_list=batch["num_segments"],
            scaling=aim_model.scaling,
            objective=objective,
            softcap=aim_model.softcap,
            sliding_window=aim_model.sliding_window,
        )

        (loss / grad_accum).backward()
        running_loss += float(loss.item())
        running_count += 1
        micro_step += 1
        batch_tokens = int(batch["student_token_count"])
        tokens_seen += batch_tokens
        pbar.update(batch_tokens)

        if micro_step % grad_accum == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % log_every == 0:
                elapsed = time.time() - start_time
                avg_loss = running_loss / max(running_count, 1)
                tok_s = tokens_seen / max(elapsed, 1e-6)
                peak_vram = (
                    torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                )
                cur_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{avg_loss:.5f}", tok_s=f"{tok_s:.0f}", vram=f"{peak_vram:.1f}G")
                with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [opt_step, tokens_seen, f"{avg_loss:.6f}", f"{cur_lr:.2e}", f"{elapsed:.1f}", f"{tok_s:.1f}", f"{peak_vram:.2f}"]
                    )
                running_loss = 0.0
                running_count = 0

        if tokens_seen >= next_save_tokens:
            tag = f"{tokens_seen // 1_000_000}M"
            save_embedding_checkpoint(
                output_dir / f"ckpt_{tag}_embed.pt",
                student_embed,
                meta={
                    "objective": objective,
                    "target_layer": target_layer,
                    "tokens_seen": tokens_seen,
                    "opt_step": opt_step,
                    "elapsed_sec": time.time() - start_time,
                    "base_model_id": base_model_id,
                    "target_tokenizer_id": target_tok_id,
                },
            )
            next_save_tokens += save_every_tokens

        elapsed_min = (time.time() - start_time) / 60.0
        if tokens_seen >= target_tokens:
            logger.info("Reached target_tokens=%d. Stopping.", target_tokens)
            break
        if max_wall_minutes is not None and elapsed_min >= max_wall_minutes:
            logger.info("Reached max_wall_minutes=%.1f. Stopping.", max_wall_minutes)
            break

    pbar.close()

    total_elapsed = time.time() - start_time
    final_path = output_dir / "final_embed.pt"
    summary = {
        "objective": objective,
        "target_layer": target_layer,
        "freeze_shared": freeze_shared,
        "tokens_seen": tokens_seen,
        "opt_steps": opt_step,
        "elapsed_sec": total_elapsed,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0,
        "compression_teacher": comp_old["chars_per_token"],
        "compression_student": comp_new["chars_per_token"],
        "base_model_id": base_model_id,
        "target_tokenizer_id": target_tok_id,
    }
    save_embedding_checkpoint(final_path, student_embed, meta=summary)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("Finished MATT training in %.1f min (tokens=%s).", total_elapsed / 60.0, f"{tokens_seen:,}")
    return final_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MATT (Model-Aware Tokenizer Transfer).")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    p.add_argument("--init-checkpoint", type=str, default=None, help="Optional cached init_embed.pt path.")
    p.add_argument("--init-method", type=str, default=None, choices=["focus", "subword_mean"])
    p.add_argument("--objective", type=str, default=None, choices=["aim", "aim_simplified"])
    p.add_argument("--target-layer", type=int, default=None)
    p.add_argument("--target-tokens", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--freeze-shared", type=str, default=None, choices=["true", "false"])
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--max-wall-minutes", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.init_method is not None:
        cfg["initialization"]["method"] = args.init_method
    if args.objective is not None:
        cfg["training"]["objective"] = args.objective
    if args.target_layer is not None:
        cfg["model"]["target_layer"] = args.target_layer
    if args.target_tokens is not None:
        cfg["data"]["target_tokens"] = args.target_tokens
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.freeze_shared is not None:
        cfg["initialization"]["freeze_shared_embeddings"] = args.freeze_shared == "true"
    if args.output_dir is not None:
        cfg["training"]["output_dir"] = args.output_dir

    run_training(
        cfg=cfg,
        init_checkpoint=args.init_checkpoint,
        max_wall_minutes=args.max_wall_minutes,
    )


if __name__ == "__main__":
    main()
