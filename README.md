# MATT: Model-Aware Tokenizer Transfer (Reimplementation)

Reimplementation of **Model-Aware Tokenizer Transfer (MATT)** ([Haltiuk & Smywiński-Pohl, NeurIPS 2026, arXiv:2510.21954](https://arxiv.org/abs/2510.21954)) for adapting `google/gemma-3-4b-pt` to a Ukrainian-centric replacement tokenizer (`tereshchenkoblue-tokenizer` / `lapa-llm/tokenizer`).

## Key Components Implemented

- `src/tokenizer_utils.py` — Vocabulary overlap inspection, compression rate (chars/token), and BPE tokenizer extension helper (Appendix C).
- `src/segmentation.py` — **Algorithm 1: Offset-Based Segmentation** (Appendix B), aligning teacher and student tokenizations into minimal shared spans without cutting across any token, with BOS handling and segment-boundary truncation.
- `src/initialization.py` — Shared-token copy, **Subword Mean** baseline, **FOCUS** (FastText similarity-weighted overlap initialization), and **`PartialScaledEmbedding`** (updates only new tokens while keeping shared embeddings frozen and preserving Gemma 3's $\sqrt{d}$ scaling).
- `src/model_wrapper.py` — Truncates the frozen transformer to the first $n$ layers (e.g., layer 12/34, a global attention layer in Gemma 3), shares a single frozen backbone between teacher and student, and captures exact segment-query attention weights $A_{\ell(i), :}$ and value states $V$ (including QK-norm, RoPE, GQA `repeat_kv`, and model scaling).
- `src/aim_loss.py` — **Attention Influence Modeling** objectives:
  - Full $\mathcal{L}_{AIM}$ (Eq. 10): causal segment-pair MSE over aggregated weighted values $\mathfrak{s}_{\ell(i), k}$.
  - Simplified $\mathcal{L}_{AIM^*}$ (Eq. 11): segment-level output MSE over $\mathfrak{o}_i$.
- `src/train.py` & `src/train_ntp.py` — Training loops for MATT and the matched-budget Frozen-Body NTP baseline, saving lightweight embedding-only checkpoints (~1.3 GB instead of 8.6 GB).
- `src/evaluate.py` — Tokenizer compression & inference speedup benchmark, tokenizer-agnostic **Bits-per-Byte (BPB)**, FLORES (`en→uk`, `uk→en`) greedy BLEU, and `lm-evaluation-harness` integration (Belebele, Global MMLU Lite).
- `MAAT.ipynb` — Thin Google Colab runner designed for a 200 Compute Units budget (CPU/L4 for debugging, G4 96GB for training & evaluation).

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Training MATT (on GPU)
```bash
python -m src.train --config configs/gemma3_4b_uk.yaml
```

### Training Frozen-Body NTP Baseline
```bash
python -m src.train_ntp --config configs/gemma3_4b_uk.yaml
```

### Evaluating a Saved Checkpoint
```bash
python -m src.evaluate --config configs/gemma3_4b_uk.yaml \
    --checkpoint checkpoints/gemma3_4b_uk_matt/step_final_embed.pt \
    --run-lm-eval
```
