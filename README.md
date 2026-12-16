# Assignment 1B: Domain LLM Adaptation and Production Optimization

BITS AIML ZG536 (LLM for GenAI). Pipeline: domain PDFs -> cleaned text -> instruction dataset -> QLoRA fine-tuning -> decoding strategies, speculative decoding, 4-bit quantization -> production cost.

## Layout

```
domain_corpus/              cleaned .txt files (one per source PDF)
scripts/                    PDF extraction and cleaning scripts
notebooks/                  Assignment_1B.ipynb and per-member working notebooks
instruction_dataset.jsonl   fine-tuning data (instruction, response)
```

## Rules for the team

- Raw PDFs, model weights, adapters and `.env` files are not committed.
- Each member commits their own work from their own GitHub account.
- Use one base model and its own tokenizer throughout.

## Status and hand-over (16-17 Dec 2026)

Variant: V3 (regulatory compliance Q&A: RBI, SEBI, IRDAI documents).
Base model: `Qwen/Qwen2.5-1.5B-Instruct`. Draft model for speculative decoding: `Qwen/Qwen2.5-0.5B-Instruct`.
GPU: Tesla T4 (Colab), so the Part C cost table uses the T4 rate. A T4 has no native bfloat16, so QLoRA training runs with float16 compute.

Done (Part A and Part B1), see `notebooks/01_part_A_and_B1.ipynb`:
- `domain_corpus/*.txt`: 6 cleaned documents (`scripts/build_corpus.py`, stats in `docs/corpus_stats.md`)
- `instruction_dataset.jsonl`: 64 validated pairs (`scripts/build_dataset.py`, stats in `docs/dataset_stats.md`)
- `data_splits/train.jsonl` (51) and `data_splits/eval.jsonl` (13), seed 42
- `results/prompts.json`: 10 prompts (first 3 = baseline, before/after and decoding prompts; all 10 = Part C benchmark)
- `results/baseline_outputs.json`: base-model answers to the first 3 prompts

Still open:
- Part B2/B3 (next member): QLoRA on `data_splits/train.jsonl` with one adapter (A, B or C), then compare against `results/baseline_outputs.json` on the same 3 prompts.
- Part C (next member): decoding strategies, speculative decoding, 4-bit NF4 and the cost table on the 10 prompts, then merge all sections into one executed notebook and export the HTML.
- Manual spot-check table in the notebook (10 to 15 pairs from `docs/dataset_audit.jsonl`).

Starting on Colab (Runtime > T4 GPU):
```
!pip install -q transformers peft bitsandbytes trl accelerate datasets
# clone this private repo with a read-only fine-grained token typed at a hidden prompt (never paste it in a cell)
```
Do not commit raw PDFs, tokens or model weights (see `.gitignore`).
