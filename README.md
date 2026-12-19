# Assignment 1B: Domain LLM Adaptation and Production Optimization (Group 34)

End-to-end production LLM pipeline for **Variant V3 (Indian Regulatory Compliance Q&A)** covering RBI, SEBI, and IRDAI guidelines.

## Team Members & Ownership (Group 34)

| Role | Name | BITS ID | Assigned Scope & Deliverables |
| :--- | :--- | :--- | :--- |
| **Member 1** | JOHN SAMUEL M | `2025aa05173` | **Part A:** Variant V3 selection, PDF extraction & cleaning (`domain_corpus/*.txt`), corpus stats, `bfloat16` baseline evaluation |
| **Member 2** | VANGAPANDU CHARAN KUMAR
 | `2025aa05186` | **Part B1:** Instruction dataset engineering (`instruction_dataset.jsonl`), quality filters, 80/20 seeded split, manual spot-check |
| **Member 3** | Anirban Gupta | `2025AA05172` | **Part B2 & B3:** 4-bit NF4 QLoRA training (`A_low`, `B_balanced`, `C_high`), hyperparameter logs, baseline vs. adapter evaluation |
| **Member 4** | Surendar S | `2025AA05428` | **Part C & Final Assembly:** Decoding strategies, speculative decoding, 4-bit quantization & T4 cost modeling, notebook merge & HTML export |

## Model & Hardware Setup
- **Base Model & Tokenizer:** `Qwen/Qwen2.5-1.5B-Instruct` (single tokenizer family across all stages)
- **Draft Model (Speculative Decoding):** `Qwen/Qwen2.5-0.5B-Instruct`
- **Training GPU (Part B2):** NVIDIA RTX PRO 6000 (`bfloat16`)
- **Inference Benchmark GPU (Part C):** Google Colab Tesla T4 (`₹3.50/hr` rate)

## Repository Structure
- `domain_corpus/` — 6 cleaned regulator text files (`494` pages, `160,907` words)
- `scripts/` — Corpus extraction (`build_corpus.py`), dataset generation (`build_dataset.py`), and notebook merge (`merge_assignment_1b.py`)
- `instruction_dataset.jsonl` — 64 grounded Q&A pairs (`51` train / `13` eval in `data_splits/`, seed `42`)
- `notebooks/` — Executed stage notebooks (`01_part_A_and_B1.ipynb`, `02_part_B2_and_B3.ipynb`, `03_part_C.ipynb`) and unified final notebook (`Assignment_1B.ipynb`)
- `Assignment_1B.html` — Exported HTML report of the executed unified notebook with all outputs visible
- `results/` — Saved JSON artifacts (`prompts.json`, `baseline_outputs.json`, `training_log.json`, `b3_adapter_vs_baseline.json`, `c1_decoding.json`, `c2_c3_benchmarks.json`)
- `docs/` — Corpus statistics and dataset audit logs

## Status: Complete (19 Dec 2026)
- **Part A (Corpus & Baseline):** Extracted and filtered 6 RBI/SEBI/IRDAI PDFs (`561` → `494` pages), logged stage-wise cleaning metrics, and evaluated the `bfloat16` base model on 3 core prompts (`notebooks/01_part_A_and_B1.ipynb`).
- **Part B1 (Instruction Dataset):** Built, validated, and manually spot-checked 64 paraphrased Q&A pairs (min 30 words/response, ≤ 8% template reuse) with an 80/20 seeded split (`notebooks/01_part_A_and_B1.ipynb`).
- **Part B2 & B3 (QLoRA & Evaluation):** Fine-tuned three 4-bit NF4 LoRA configurations (`A_low`, `B_balanced`, `C_high`) and completed the side-by-side baseline vs. adapter comparison (`notebooks/02_part_B2_and_B3.ipynb`).
- **Part C (Inference & Cost Analysis):** Benchmarked 7 decoding configurations on 3 prompts, speculative decoding (`1.5B` + `0.5B`), and 4-bit NF4 quantization across all 10 prompts on a Tesla T4 (`notebooks/03_part_C.ipynb`).
- **Final Submission Bundle:** Merged all sections into `notebooks/Assignment_1B.ipynb` and exported `Assignment_1B.html` alongside `instruction_dataset.jsonl` and `domain_corpus/*.txt`.

## Team Rules
- Do not commit raw PDFs, model weights, adapter checkpoints, or API tokens (`.gitignore`).
- Commit changes from each member's own GitHub account.
