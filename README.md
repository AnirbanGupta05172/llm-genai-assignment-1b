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
