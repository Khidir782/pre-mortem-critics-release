# Pre-Mortem Critics: Constrained Scaf-GRPO

Official code, evaluation splits, raw logs, and paper for **Pre-Mortem Critics: Enforcing Low False-Positive JSON Defect Localization via Constrained Scaf-GRPO**.

**Author:** Muhammad Khidir Bin Mansor (`muhammadkhidir.m17@gmail.com`) | [ORCID: 0009-0009-5825-7718](https://orcid.org/0009-0009-5825-7718)  
**Code & Data:** [github.com/khidir782/pre-mortem-critics-release](https://github.com/khidir782/pre-mortem-critics-release)  
**Zenodo DOI (v1.0.0):** `10.5281/zenodo.25598980` (all versions: `10.5281/zenodo.25598979`)

## Overview

Small language models trained only with supervised fine-tuning (SFT) to act as structured JSON critics suffer from severe false-positive inflation and collapse under out-of-distribution (OOD) schema renaming. **Constrained Scaf-GRPO** trains a 3B LoRA critic (`Llama-3.2-3B-Instruct`, 9.18M trainable parameters / 0.2848%) on a single GPU by combining:

- **On-Demand Fault-Type Scaffolding:** Appends a concise fault-type hint only when all $G$ rollouts fail ($\max_i R_i = 0$), escaping zero-gradient stalls and self-terminating as competence grows.
- **Decoupled Lagrangian Advantage Normalization:** Standardizes task reward and binary false-positive cost independently prior to combination via a dual multiplier $\lambda$ targeting an explicit FPR ceiling ($\tau \le 5\%$).
- **v2 Refinements:** In-verifier JSONPath prefix normalization (`norm_loc`), 35% synthetic key renaming, and a frozen-reference KL anchor via `model.disable_adapter()` ($\beta = 0.02$).

## Key Results (Held-Out, $n=300$ per split; SFT baseline $n=50$)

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

*Note: `Loc. EM (norm)` uses type-gated normalized JSONPath matching (`loc_ok` in `src/verifier.py`).*

## Repository Structure

```text
pre-mortem-critics-release/
├── paper/
│   ├── main.tex                    # LaTeX manuscript source
│   ├── main.pdf                    # Compiled PDF
│   ├── refs.bib                    # BibTeX references
│   ├── plot_curves.py              # Figure generation script
│   └── training_curves*.pdf        # Generated training plots
├── src/
│   ├── verifier.py                 # Deterministic JSONPath verifier & reward scorer
│   ├── train_constrained_grpo.py   # Constrained Scaf-GRPO trainer
│   ├── fault_injector.py           # Mutation-based fault injection pipeline
│   ├── build_sft_data.py           # SFT dataset builder
│   ├── eval_peft.py                # LoRA adapter evaluation script
│   └── eval_baseline.py            # Zero-shot baseline evaluation script
├── data/                           # Synthetic train, SFT, ID (synth_val_300), and OOD splits
├── results/                        # Raw evaluation JSONs (baseline, SFT, v2 400 & 1200)
├── logs/                           # Raw training logs (T4 v1, A10G v2 400 & 1200)
├── requirements.txt
├── LICENSE                         # Apache-2.0 license
├── osaudit.toml                    # Open-source audit metadata
└── README.md
```
