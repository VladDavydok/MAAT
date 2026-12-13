"""Evaluation suite for MATT: Compression, Speedup, Bits-per-Byte, FLORES BLEU, and lm-eval."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import sacrebleu
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .data import stream_text_corpus
from .model_wrapper import (
    _load_pretrained_lm,
    export_hf_model_dir,
    load_full_model_with_transferred_embeddings,
)
from .tokenizer_utils import measure_compression_rate
from .train import resolve_dtype

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("matt.evaluate")


@torch.no_grad()
def evaluate_bits_per_byte(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    max_seq_len: int = 512,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute tokenizer-agnostic Bits-per-Byte (BPB) on held-out Ukrainian texts.

    Unlike token-level perplexity, BPB can be fairly compared across different tokenizers:
        BPB = sum(NLL_nats) / (ln(2) * sum(utf8_bytes))
    """
    model.eval()
    total_nll_nats = 0.0
    total_bytes = 0
    total_tokens = 0

    for text in tqdm(texts, desc="Evaluating BPB"):
        if not text or len(text.strip()) < 20:
            continue
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] < 4:
            continue

        # Measure exact UTF-8 byte length of the scored decoded span (excluding BOS)
        has_bos = tokenizer.bos_token_id is not None and input_ids[0, 0].item() == tokenizer.bos_token_id
        scored_ids = input_ids[0, 1:] if has_bos else input_ids[0, 1:]
        decoded_scored = tokenizer.decode(scored_ids, skip_special_tokens=True)
        n_bytes = len(decoded_scored.encode("utf-8"))
        if n_bytes == 0:
            continue

        outputs = model(input_ids=input_ids, use_cache=False)
        logits = outputs.logits[:, :-1, :].float()
        labels = input_ids[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        total_nll_nats += float(nll.item())
        total_bytes += n_bytes
        total_tokens += int(labels.numel())

    bpb = total_nll_nats / (math.log(2.0) * max(total_bytes, 1))
    avg_nll_per_tok = total_nll_nats / max(total_tokens, 1)
    return {
        "bits_per_byte": bpb,
        "token_ppl_reference_only": math.exp(min(avg_nll_per_tok, 20.0)),
        "total_bytes": float(total_bytes),
        "total_tokens": float(total_tokens),
    }


@torch.no_grad()
def benchmark_generation_speed(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int = 80,
    device: str = "cuda",
) -> dict[str, float]:
    """Measure real generation throughput in both tokens/sec and Ukrainian chars/sec."""
    model.eval()
    # Warmup
    warm = tokenizer(prompts[0], return_tensors="pt").to(device)
    _ = model.generate(**warm, max_new_tokens=16, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    total_chars = 0
    total_new_tokens = 0
    t0 = time.perf_counter()

    for prompt in prompts:
        inp = tokenizer(prompt, return_tensors="pt").to(device)
        in_len = inp["input_ids"].shape[1]
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_ids = out[0, in_len:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        total_new_tokens += int(gen_ids.shape[0])
        total_chars += len(gen_text)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return {
        "tokens_per_sec": total_new_tokens / max(elapsed, 1e-6),
        "chars_per_sec": total_chars / max(elapsed, 1e-6),
        "chars_per_gen_token": total_chars / max(total_new_tokens, 1),
        "elapsed_sec": elapsed,
    }


@torch.no_grad()
def evaluate_flores_translation(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    num_samples: int = 200,
    num_fewshot: int = 3,
    batch_size: int = 16,
    device: str = "cuda",
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate 3-shot greedy translation on FLORES+ (en->uk and uk->en) with sacreBLEU.

    Uses left-padded batched generation and stop_strings=['\\n'] (~20x faster than batch=1).
    Prompt format follows Appendix I of the MATT paper:
        English text: {src}\\nUkrainian text: {tgt}
    """
    model.eval()
    en_texts: list[str] = []
    uk_texts: list[str] = []
    source_name = "flores_plus"

    try:
        ds_en = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="dev", token=hf_token)
        ds_uk = load_dataset("openlanguagedata/flores_plus", "ukr_Cyrl", split="dev", token=hf_token)
        en_texts = [row["text"] for row in ds_en]
        uk_texts = [row["text"] for row in ds_uk]
    except Exception as exc1:
        logger.warning("Could not load openlanguagedata/flores_plus (%s); trying google/wmt24pp (en-uk_UA) fallback.", exc1)
        try:
            ds_wmt = load_dataset("google/wmt24pp", "en-uk_UA", split="train", token=hf_token)
            en_texts = [row["source"] for row in ds_wmt if not row.get("is_bad_source", False)]
            uk_texts = [row["target"] for row in ds_wmt if not row.get("is_bad_source", False)]
            source_name = "wmt24pp"
        except Exception as exc2:
            logger.error("Could not load any translation benchmark (%s). Skipping translation eval.", exc2)
            return {"error": str(exc2)}

    shots_en = en_texts[:num_fewshot]
    shots_uk = uk_texts[:num_fewshot]
    eval_en = en_texts[num_fewshot : num_fewshot + num_samples]
    eval_uk = uk_texts[num_fewshot : num_fewshot + num_samples]

    orig_padding_side = tokenizer.padding_side
    orig_pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def _run_direction(src_list: list[str], tgt_list: list[str], src_label: str, tgt_label: str) -> tuple[float, list[dict[str, str]]]:
        prefix_parts = [
            f"{src_label} text: {s}\n{tgt_label} text: {t}"
            for s, t in zip(
                shots_en if src_label == "English" else shots_uk,
                shots_uk if src_label == "English" else shots_en,
            )
        ]
        fewshot_prefix = "\n\n".join(prefix_parts) + "\n\n"
        prompts = [f"{fewshot_prefix}{src_label} text: {src}\n{tgt_label} text:" for src in src_list]

        preds: list[str] = []
        samples_preview: list[dict[str, str]] = []

        for start in tqdm(range(0, len(prompts), batch_size), desc=f"FLORES {src_label}->{tgt_label} (bs={batch_size})"):
            batch_prompts = prompts[start : start + batch_size]
            inp = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            in_len = inp["input_ids"].shape[1]
            out = model.generate(
                **inp,
                max_new_tokens=128,
                do_sample=False,
                stop_strings=["\n"],
                tokenizer=tokenizer,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_ids = out[:, in_len:]
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for j, raw in enumerate(decoded):
                pred = raw.split("\n")[0].strip()
                preds.append(pred)
                idx = start + j
                if idx < 3:
                    samples_preview.append({"src": src_list[idx], "ref": tgt_list[idx], "pred": pred})

        bleu = sacrebleu.corpus_bleu(preds, [tgt_list]).score
        return float(bleu), samples_preview

    try:
        bleu_en_uk, prev_en_uk = _run_direction(eval_en, eval_uk, "English", "Ukrainian")
        bleu_uk_en, prev_uk_en = _run_direction(eval_uk, eval_en, "Ukrainian", "English")
    finally:
        tokenizer.padding_side = orig_padding_side
        tokenizer.pad_token_id = orig_pad_token_id

    return {
        "benchmark": source_name,
        "flores_en_uk_bleu": bleu_en_uk,
        "flores_uk_en_bleu": bleu_uk_en,
        "samples_en_uk": prev_en_uk,
        "samples_uk_en": prev_uk_en,
    }


def run_lm_eval_harness(
    model_path_or_id: str,
    tasks: list[str],
    num_fewshot: int = 3,
    output_dir: str = "results/lm_eval",
    dtype: str = "bfloat16",
    batch_size: str = "auto",
    mmlu_limit: Optional[int] = None,
) -> dict[str, Any]:
    """Run EleutherAI lm-evaluation-harness (Appendix I protocol: 3-shot, add_bos_token=True).

    Runs Belebele on full 900 examples and Global MMLU (uk) with optional per-subject limit.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model_args = f"pretrained={model_path_or_id},dtype={dtype},add_bos_token=True"
    combined_results: dict[str, Any] = {}

    for task in tasks:
        task_out = str(Path(output_dir) / task)
        cmd = [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            model_args,
            "--tasks",
            task,
            "--num_fewshot",
            str(num_fewshot),
            "--batch_size",
            batch_size,
            "--output_path",
            task_out,
        ]
        if mmlu_limit is not None and "mmlu" in task:
            cmd.extend(["--limit", str(mmlu_limit)])

        logger.info("Running lm-evaluation-harness: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
            json_files = sorted(Path(task_out).rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
            if json_files:
                with open(json_files[-1], "r", encoding="utf-8") as f:
                    data = json.load(f)
                combined_results.update(data.get("results", {}))
        except subprocess.CalledProcessError as exc:
            logger.error("lm_eval failed for task '%s' (%s); continuing.", task, exc)
            combined_results[task] = {"error": str(exc)}

    return combined_results


def evaluate_model(
    cfg: dict[str, Any],
    name: str,
    checkpoint: Optional[str] = None,
    run_lm_eval: bool = False,
    run_flores: bool = True,
    output_json: Optional[str] = None,
    tmp_export_dir: str = "/tmp/matt_hf_export",
    hf_token: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate either the original baseline (`checkpoint=None`) or a transferred checkpoint."""
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_str = cfg["model"].get("dtype", "bfloat16")
    dtype = resolve_dtype(dtype_str)

    base_model_id = cfg["model"]["base_model_id"]
    tok_id = base_model_id if checkpoint is None else cfg["model"]["target_tokenizer_id"]
    tokenizer = AutoTokenizer.from_pretrained(tok_id, use_fast=True, token=hf_token)

    # Resume from existing JSON if BPB/Speed/FLORES were already computed
    results: dict[str, Any] = {
        "name": name,
        "base_model_id": base_model_id,
        "tokenizer_id": tok_id,
        "checkpoint": checkpoint,
    }
    if output_json and os.path.exists(output_json):
        with open(output_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if isinstance(prev, dict):
            results.update(prev)

    need_intrinsic = not (
        "bpb" in results
        and "speed" in results
        and (not run_flores or ("flores" in results and "flores_en_uk_bleu" in results.get("flores", {})))
    )

    if need_intrinsic:
        bpb_docs = int(cfg["evaluation"].get("bpb_documents", 300))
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
            if len(val_texts) >= bpb_docs:
                break

        results["compression"] = measure_compression_rate(tokenizer, val_texts)

        if checkpoint is None:
            model = _load_pretrained_lm(base_model_id, dtype=dtype, hf_token=hf_token).to(device).eval()
        else:
            model = load_full_model_with_transferred_embeddings(
                base_model_id=base_model_id,
                embed_weight_path=checkpoint,
                dtype=dtype,
                hf_token=hf_token,
                device=device,
            )

        results["bpb"] = evaluate_bits_per_byte(model, tokenizer, val_texts, device=device)

        uk_prompts = [
            "Києво-Могилянська академія — один із найстаріших університетів Східної Європи. Історія закладу",
            "Машинне навчання дозволяє комп'ютерам знаходити закономірності в даних. Основні напрями включають",
            "Токенізація тексту є критичним етапом для великих мовних моделей, особливо для української мови, оскільки",
        ]
        results["speed"] = benchmark_generation_speed(model, tokenizer, uk_prompts, device=device)

        if run_flores:
            flores_n = int(cfg["evaluation"].get("flores_samples", 200))
            flores_bs = int(cfg["evaluation"].get("flores_batch_size", 16))
            results["flores"] = evaluate_flores_translation(
                model=model,
                tokenizer=tokenizer,
                num_samples=flores_n,
                num_fewshot=int(cfg["evaluation"].get("num_fewshot", 3)),
                batch_size=flores_bs,
                device=device,
                hf_token=hf_token,
            )

        if output_json:
            out_path = Path(output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        logger.info("Reusing cached BPB/Speed/FLORES for '%s' from %s.", name, output_json)

    if run_lm_eval:
        tasks = list(cfg["evaluation"].get("tasks_discriminative", ["belebele_ukr_Cyrl", "global_mmlu_full_uk"]))
        mmlu_limit = cfg["evaluation"].get("mmlu_limit_per_subject", 20)
        lm_eval_dir = str(Path(output_json).parent / f"lm_eval_{name}") if output_json else f"results/lm_eval_{name}"
        if checkpoint is None:
            results["lm_eval"] = run_lm_eval_harness(
                model_path_or_id=base_model_id,
                tasks=tasks,
                num_fewshot=int(cfg["evaluation"].get("num_fewshot", 3)),
                output_dir=lm_eval_dir,
                dtype=dtype_str,
                mmlu_limit=mmlu_limit,
            )
        else:
            if os.path.exists(tmp_export_dir):
                shutil.rmtree(tmp_export_dir)
            export_hf_model_dir(
                base_model_id=base_model_id,
                target_tokenizer_id=tok_id,
                embed_weight_path=checkpoint,
                export_dir=tmp_export_dir,
                dtype=dtype,
                hf_token=hf_token,
            )
            try:
                results["lm_eval"] = run_lm_eval_harness(
                    model_path_or_id=tmp_export_dir,
                    tasks=tasks,
                    num_fewshot=int(cfg["evaluation"].get("num_fewshot", 3)),
                    output_dir=lm_eval_dir,
                    dtype=dtype_str,
                    mmlu_limit=mmlu_limit,
                )
            finally:
                shutil.rmtree(tmp_export_dir, ignore_errors=True)

    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info("Saved evaluation report to %s", out_path)

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MATT / Baseline models.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--name", type=str, required=True, help="Run label (e.g. baseline, focus, matt, ntp).")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to embed_weight .pt (omit for base model).")
    p.add_argument("--run-lm-eval", action="store_true", help="Run lm-evaluation-harness (Belebele, Global MMLU).")
    p.add_argument("--skip-flores", action="store_true")
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = evaluate_model(
        cfg=cfg,
        name=args.name,
        checkpoint=args.checkpoint,
        run_lm_eval=args.run_lm_eval,
        run_flores=not args.skip_flores,
        output_json=args.output_json or f"results/{args.name}_eval.json",
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
