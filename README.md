# Pre-Mortem Critics: Constrained Scaf-GRPO

Official code, evaluation splits, raw logs, and paper for **Pre-Mortem Critics: Enforcing Low False-Positive JSON Defect Localization via Constrained Scaf-GRPO**.

**Author:** Muhammad Khidir Bin Mansor (`muhammadkhidir.m17@gmail.com`) | [ORCID: 0009-0009-5825-7718](https://orcid.org/0009-0009-5825-7718)  
**Code & Data:** [github.com/khidir782/pre-mortem-critics-release](https://github.com/khidir782/pre-mortem-critics-release)  
**Zenodo DOI (v2.0.0):** [`10.5281/zenodo.25600972`](https://zenodo.org/records/25600972) (all versions: `10.5281/zenodo.25598979`)

## Overview

Small language models trained only with supervised fine-tuning (SFT) to act as structured JSON critics suffer from severe false-positive inflation and collapse under out-of-distribution (OOD) schema renaming. **Constrained Scaf-GRPO** trains compact LoRA critics (`Llama-3.2-3B-Instruct` at 9.18M trainable params / 0.2848%, and `Qwen/Qwen3-4B-Instruct-2507` at 11.80M trainable params / 0.2924%) on a single GPU by combining:

- **On-Demand Fault-Type Scaffolding:** Appends a concise fault-type hint only when all $G$ rollouts fail ($\max_i R_i = 0$), escaping zero-gradient stalls and self-terminating as competence grows.
- **Decoupled Lagrangian Advantage Normalization:** Standardizes task reward and binary false-positive cost independently prior to combination via a dual multiplier $\lambda$ targeting an explicit FPR ceiling ($\tau \le 5\%$).
- **v2 Refinements:** In-verifier JSONPath prefix normalization (`norm_loc`), 35% synthetic key renaming, and a frozen-reference KL anchor via `model.disable_adapter()` ($\beta = 0.02$).
- **v3 Refinements (core + compatibility):**
  - *Core:* Payload-grounded anti-hallucination check (`--use-payload-check`, `ConstraintDrop` exempted), consistent `spec_description` + `payload` alpha-renaming with `full_keys` preserving dropped-key `location` annotations (fixing `63` OOD and `543` train `null` locations), rotating key prefixes (`field_`, `col_`, `attr_`, `k_`, `prop_`) at 85% training renaming, ablation flags (`--no-scaffold`, `--scalarize`), and a 200-sample real-world API OOD split across 111 schemas (`data/real_api_eval_200.jsonl`).
  - *Compatibility:* Replaced `<think>` with a one-sentence `<analysis>` tag (verifier accepts both) to avoid `Qwen3-4B-Instruct-2507`'s `<think>` → `<tool_call>` collision, and enabled `attn_implementation="sdpa"` on CUDA.

## Key Results

### v1 & v2 — `Llama-3.2-3B-Instruct` (Held-Out, $n=300$ per split; SFT baseline $n=50$)

| Split | Method | Parse | F1 | FPR ↓ | Type EM | Loc. EM (str / norm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ID | SFT Baseline (v2, $n=50$) | 96.0% | 69.6% | 54.5% | -- | 33.3% / -- |
| ID | Scaf-GRPO v1 (400 steps, T4) | **100.0%** | 72.3% | 12.2% | 39.5% | 0.0% / 29.0% |
| ID | Scaf-GRPO v2 (`step_100`, T4) | 24.0% | 24.7% | **3.3%** | 8.6% | 0.0% / 7.6% |
| ID | Scaf-GRPO v2 (`step_400`, A10G) | 99.0% | 68.2% | 28.9% | 34.3% | 0.0% / 25.7% |
| ID | Scaf-GRPO v2 (`step_1200`, A10G) | 98.7% | **74.9%** | 13.3% | **41.0%** | 0.0% / **30.0%** |
| OOD | SFT Baseline (v2, $n=50$) | **100.0%** | **79.5%** | 100.0% | -- | 9.1% / -- |
| OOD | Scaf-GRPO v1 (400 steps, T4) | 98.7% | 77.3% | 52.2% | **38.6%** | 4.3% / **6.2%** |
| OOD | Scaf-GRPO v2 (`step_100`, T4) | 9.0% | 10.8% | **0.0%** | 5.2% | 0.0% / 0.5% |
| OOD | Scaf-GRPO v2 (`step_400`, A10G) | 80.0% | 71.1% | 58.9% | 30.0% | 1.0% / 2.9% |
| OOD | Scaf-GRPO v2 (`step_1200`, A10G) | 72.7% | 67.4% | 26.7% | 28.6% | 0.0% / 2.9% |

### v3 — Cross-Backbone Apples-to-Apples (`v3-fixed`, 600 steps, `lr=1e-5`, `kl_beta=0.01`)

| Split | Model | Variant | Parse | F1 | FPR ↓ | Type EM | Loc. EM (norm) | Halluc. |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ID ($n=300$) | `Llama-3.2-3B` | Base (`none`) | 66.67% | 55.05% | 30.00% | 15.71% | 9.05% | 1.71% |
| ID ($n=300$) | `Llama-3.2-3B` | v3-fixed (600) | 85.67% | 71.50% | 52.22% | 30.00% | 17.62% | 0.53% |
| ID ($n=300$) | `Qwen3-4B` | Base (`none`) | **100.0%** | 83.52% | 2.22% | **70.48%** | **68.57%** | **0.00%** |
| ID ($n=300$) | `Qwen3-4B` | v3-fixed (600) | **100.0%** | **83.75%** | **1.11%** | 70.00% | **68.57%** | **0.00%** |
| OOD (legacy) | `Qwen3-4B` | v3 (broken spec) | 100.0% | 82.35% | 100.0% | 54.76% | 19.05% | 0.00% |
| OOD-v2 ($n=300$) | `Llama-3.2-3B` | Base (`none`) | 80.33% | 34.22% | **8.89%** | 6.67% | 5.24% | **0.00%** |
| OOD-v2 ($n=300$) | `Llama-3.2-3B` | v3-fixed (600) | 85.33% | 37.23% | 14.44% | 10.00% | 9.05% | **0.00%** |
| OOD-v2 ($n=300$) | `Qwen3-4B` | Base (`none`) | 99.67% | 84.16% | 14.44% | 71.90% | 68.57% | **0.00%** |
| OOD-v2 ($n=300$) | `Qwen3-4B` | v3-fixed (600) | **100.0%** | **84.62%** | 16.67% | **75.24%** | **71.90%** | **0.00%** |
| Real API ($n=200$) | `Llama-3.2-3B` | Base (`none`) | 64.50% | 72.65% | 26.67% | 59.29% | 52.86% | **0.00%** |
| Real API ($n=200$) | `Llama-3.2-3B` | v3-fixed (600) | 88.00% | 87.94% | 30.00% | **84.29%** | 76.43% | **0.00%** |
| Real API ($n=200$) | `Qwen3-4B` | Base (`none`) | 93.00% | 91.12% | **1.67%** | 80.00% | 80.00% | **0.00%** |
| Real API ($n=200$) | `Qwen3-4B` | v3-fixed (600) | **94.50%** | **92.37%** | **1.67%** | 82.14% | **82.14%** | **0.00%** |

*Note: `Loc. EM (norm)` uses type-gated normalized JSONPath matching (`loc_ok` in `src/verifier.py`, updated to accept bracketless `analysis`/`think` prefixes emitted by `Llama-3.2-3B-Instruct`; verified unchanged across all 1,600 `Qwen3-4B` rows). Constrained Scaf-GRPO improves detection and localization on both backbones across all 3 splits (`+25.0 pp` Type EM / `+23.6 pp` Loc. EM on `Llama-3.2-3B` Real API), while `Qwen3-4B` excels on Clean FPR control (`1.11%` ID / `1.67%` Real API) and OOD-v2 alpha-renaming (`71.90%` vs `9.05%` Loc. EM).*

## Repository Structure

```text
pre-mortem-critics-release/
├── paper/
│   ├── main.tex                    # LaTeX manuscript source (8 pages)
│   ├── main.pdf                    # Compiled PDF
│   ├── refs.bib                    # BibTeX references
│   ├── plot_curves.py              # Figure generation script
│   └── training_curves*.pdf        # Generated training plots (v1/v2 & v3)
├── src/
│   ├── verifier.py                 # Deterministic JSONPath verifier & reward scorer
│   ├── train_constrained_grpo.py   # Constrained Scaf-GRPO trainer
│   ├── fault_injector.py           # Mutation-based fault injection (consistent renaming)
│   ├── build_real_eval.py          # Streaming real-world API eval builder (Glaive v2)
│   ├── build_sft_data.py           # SFT dataset builder
│   ├── eval_peft.py                # LoRA adapter evaluation script
│   └── eval_baseline.py            # Zero-shot baseline evaluation script
├── data/                           # Train (v1/v2/v3/v3_fixed), ID, OOD (v1/v2), & real API splits
├── results/                        # Raw evaluation JSONs (v1/v2, Qwen3-4B Base/v3/v3-fixed)
├── logs/                           # Raw training & eval logs (T4 v1, A10G v2 & v3)
├── requirements.txt
├── LICENSE                         # Apache-2.0 license
├── osaudit.toml                    # Open-source audit metadata
└── README.md
```
