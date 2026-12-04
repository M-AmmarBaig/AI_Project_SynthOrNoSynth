# Synthetic Human Population Synthesis: Prompted LLMs vs. Classical Tabular Generators

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A multi-domain AI research repository benchmarking **prompted Large Language Models (LLMs)** against **classical in-domain tabular generators** (`Naive Independent`, `Stratified Sampler`, `Gaussian Copula`, `Discrete Bayesian Network`, and `Custom Tabular VAE`) across three real human datasets (**Retail Marketing**, **Framingham Clinical Cardiovascular Cohort**, and **Airline Passenger Satisfaction Likert Survey**).

> **Start Here (Partners & AI Assistants):**
> - **[`HANDOVER.md`](HANDOVER.md)** — Complete context handover, verified `v1` vs. `v2` results ledger, exact CLI commands, and prioritized roadmap.
> - **[`outputs/PROJECT_REVIEW.txt`](outputs/PROJECT_REVIEW.txt)** & **[`outputs/IMPLEMENTATION_STATUS.txt`](outputs/IMPLEMENTATION_STATUS.txt)** — Full methodological audit (Dec 1, 2026) and corrected `v2` research controls status.

---

## Repository Structure

```text
├── configs/
│   ├── models.json                      # OpenRouter API registry (free + paid Kimi K2.5, Qwen3-235B, Qwen3-32B, Gemini 2.5 Flash)
│   ├── manual_models.json               # Manual chat evaluation roster (GPT, Gemini, Claude, Kimi, Qwen web surfaces)
│   ├── schemas.json                     # Canonical strict schema/range/binary validators
│   ├── product_experiment.json          # Unseen-product generalization holdout protocol
│   └── dataset_candidates.json          # Vetted product-linked human survey dataset candidates
├── data/
│   ├── raw/                             # 5 real human datasets (3 active + 2 backup: Telco Churn, Adult Census)
│   ├── processed/                       # Historical v1 splits (see outputs/known_data_v2/ for zero-overlap v2 splits)
│   ├── synthetic_stage1/                # Historical v1 classical generator outputs
│   └── synthetic_llm/                   # Historical v1 OpenRouter LLM outputs (27 runs across 3 models x 3 domains x 2 regimes)
├── docs/
│   └── ResearchPapers/                  # 10 verified peer-reviewed / arXiv PDFs + LITERATURE_MATRIX.md
├── notebooks/                           # Chronological notebooks 01 through 05
├── outputs/
│   ├── known_data_v2/                   # Corrected zero-overlap known-data splits, classical runs, tables & figures
│   ├── manual_experiments/              # Provenance-tracked manual chat prompt tasks
│   ├── tables/                          # Schema validation audit, 5-seed retrospective revalidation, historical benchmarks
│   ├── figures/                         # Diagnostic & paper figures
│   ├── PROJECT_REVIEW.txt               # Independent methodological audit (2026-12-01)
│   ├── IMPLEMENTATION_STATUS.txt        # v2 refactor status & remaining experimental requirements
│   ├── Final_Research_Paper.pdf         # Historical v1 11-page paper snapshot (rebuild after fresh v2 LLM/product runs)
│   └── Interim_Demo_Technical_Report.pdf# Historical v1 interim report snapshot
├── src/                                 # Shared research controls, metrics, known-data runner, revalidator, manual chat CLI, PDF builders
├── tests/                               # Unit tests for schema validation, split overlap, and evaluation metrics
├── .env.example                         # Environment variable template (real .env is gitignored)
├── requirements.txt                     # Python dependencies
└── HANDOVER.md                          # Complete partner & AI continuation handover
```

---

## Quickstart

### 1. Environment & Tests
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Run Corrected Known-Data Pipeline & Offline Retrospective Revalidation
```bash
python -m src.run_known_data
python -m src.revalidate_benchmark
```

### 3. Manual Chat Prompt Export / Response Import (Zero API Cost)
```bash
python -m src.manual_experiment export --domain marketing --regime r1_zeroshot --rows 120 --model-label "Kimi K2.5" --effort high
python -m src.manual_experiment import --manifest outputs/manual_experiments/<UUID>/manifest.json --response path/to/response.txt
```

---

## Summary of Current Verified State (`v2` Audit & Controls)
- **Corrected Marketing Split (`outputs/known_data_v2/`, zero train/test profile overlap, `1,760` train / `445` test):**
  - Behavioral features strongly lift logistic-regression AUC over demographics alone (`0.700 -> 0.823`).
  - Full-train classical TSTR ROC-AUC: `Gaussian Copula` (`0.811`, `98.5%`), `Custom Tabular VAE` (`0.793`, `96.3%`), `Bayesian Network` (`0.676`), `Stratified Sampler` (`0.582`), `Naive Independent` (`0.358`).
- **Strict Validation & Equal-Filter Retrospective Audit (`outputs/tables/schema_validation_audit.csv`, `retrospective_summary.csv`):**
  - Enforces full numeric/binary/category validation (catching previously hidden schema failures such as `49/50` invalid `male` entries in `framingham_nemotron_3_5_light_r1_zeroshot.csv`) and evaluates classical baselines under the same empirical rule filter as curated LLMs across 5 matched draws.
- **Next Required Experiments (see [`HANDOVER.md`](HANDOVER.md)):** Fresh independent multi-seed LLM collections (with/without explicit rule instructions), paid frontier models (`Kimi`, `Qwen`, `Gemini`, `Claude`, `GPT`), unseen product-linked human validation (`configs/dataset_candidates.json`), and a data-driven rebuild of `Final_Research_Paper.pdf`.

---

## Verified References (All 10 PDFs in `docs/ResearchPapers/`)
See [`docs/ResearchPapers/LITERATURE_MATRIX.md`](docs/ResearchPapers/LITERATURE_MATRIX.md) for exact paper-to-code traceability:
- **[1] Xu et al. (NeurIPS 2019):** *Modeling Tabular Data using Conditional GAN* (`arXiv:1907.00503`)
- **[2] Borisov et al. (ICLR 2023):** *Language Models are Realistic Tabular Data Generators (GReaT)* (`arXiv:2210.06280`)
- **[3] Seedat et al. (ICML 2024):** *Curated LLM (CLLM)* (`arXiv:2312.12112`)
- **[4] Argyle et al. (*Political Analysis*, 2023):** *Out of One, Many* (`arXiv:2209.06899`)
- **[5] Bisbee et al. (*Political Analysis*, 2024):** *Synthetic Replacements for Human Survey Data? The Perils of LLMs*
- **[6] Cheng, Piccardi, & Yang (2023):** *CoMPosT: Characterizing and Evaluating Caricature in LLM Simulations* (`arXiv:2310.11501`)
- **[7] Sun et al. (2024):** *Random Silicon Sampling* (`arXiv:2402.18144`)
- **[8] Ge et al. (2024):** *Scaling Synthetic Data Creation with 1,000,000,000 Personas (Persona Hub)* (`arXiv:2406.20094`)
- **[9] Wang, Morgenstern, & Dickerson (2024):** *Large Language Models That Replace Human Participants Can Harmfully Misportray and Flatten Identity Groups* (`arXiv:2402.01908`)
- **[10] Maier et al. (2025):** *LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings* (`arXiv:2510.08338`)
