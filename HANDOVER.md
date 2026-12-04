# AI Research Project — Complete Partner & AI Context Handover (`HANDOVER.md`)

> **How to Use This File:** Paste or load this entire Markdown file into your AI assistant's context window (Claude, Gemini, ChatGPT, Codex, Antigravity) alongside the cloned repo. It contains the exact current state as of **December 2026**, including **both** the initial exploratory benchmark (`v1`) **and** the rigorous **December 1 Audit & `v2` Research Controls Refactor**, so you never repeat solved bugs or cite uncorrected numbers.
>
> **Repository:** `https://github.com/M-AmmarBaig/AI_Project_SynthOrNoSynth`

---

## 1. Current Project Identity & Exact Status

### What This Project Is Right Now
A comparative AI research benchmark investigating:
> **Under explicitly defined information budgets and strict schema/domain controls, how do prompted Large Language Models (LLMs) compare against classical in-domain tabular generators (`Naive Independent`, `Stratified Sampler`, `Gaussian Copula`, `Discrete Bayesian Network`, `Custom Tabular VAE`) on valid-row yield, population fidelity, constraint compliance, and downstream utility across diverse human datasets—and how can this extend to unseen products?**

### Chronological History (Why Both `v1` and `v2` Artifacts Exist in This Repo)
1. **Stage A — Interim Milestone (`v1` Historical Exploratory Run, Nov 2026):**
   - Built `notebooks/01_DataAudit_Cleaning.ipynb` & `02_Stage1_Synthesis.ipynb` on `marketing_campaign.csv`.
   - Post-interim pivot per instructor feedback: classical tabular models are schema-locked to one spreadsheet; expand to **3 diverse real domains** (`Marketing`, `Framingham Clinical`, `Airline Likert`) and benchmark **3 cross-ecosystem OpenRouter free LLMs** (`Nemotron-3-Ultra-550B`, `Nemotron-3.5-Lightning`, `ERNIE-5.5-Flash`) across Zero-Shot (`R1`) vs. Few-Shot + Persona-Seeded + Rule-Curated (`R2`), plus an exploratory **Maier et al. (2025) SSR** pilot (`notebooks/03`–`05`, `outputs/Final_Research_Paper.pdf`).
2. **Stage B — Critical Independent Audit & `v2` Controls Refactor (Dec 1, 2026 — READ `outputs/PROJECT_REVIEW.txt` & `outputs/IMPLEMENTATION_STATUS.txt`!):**
   - A rigorous research review (`outputs/PROJECT_REVIEW.txt`) caught **key methodological defects** in the `v1` run:
     - **Schema validation gap:** `v1` parser checked numeric convertibility, not declared binary/range bounds (`49/50` rows in `framingham_nemotron_3_5_light_r1_zeroshot.csv` had invalid `male` values up to `120`!).
     - **Marketing train/test profile overlap:** `57/441` (`12.9%`) `v1` marketing test rows matched a training row on all non-ID fields, and IQR thresholds were estimated before splitting.
     - **Confounded semantic-superiority claim:** `v1` R1 prompts explicitly *instructed* LLMs on `sysBP > diaBP`, smoking consistency, and delay bounds while classical generators received no equivalent rule filter, and R2 filtered violations before scoring.
     - **Citation & method-naming precision:** Fixed misattributed title for `arXiv:2402.01908` (Wang et al.'s real title is *"Large language models that replace human participants can harmfully misportray and flatten identity groups"*); clarified accurate method labels (**Custom Tabular VAE**, **Stratified Sampler**, **Duplicate Rate**, **Rule-Based Curation**).
     - **Single-run variance & unequal $N$:** `N=150` was a cap rather than matched across every cell, with single-seed real subsampling.
   - **What Was Immediately Fixed & Implemented in `v2` (`src/` + `outputs/known_data_v2/` + `tests/`):**
     - `src/research_controls.py` + `configs/schemas.json` + `tests/test_research_controls.py`: Strict field-level schema/range/binary validation with explicit rejected-row logging (`outputs/tables/schema_validation_audit.csv`) and prompt/model/settings cache fingerprinting (`API calls default OFF`).
     - `src/run_known_data.py` -> `outputs/known_data_v2/`: Freshly re-executed known-data pipelines with **zero train/test profile overlap** (`1,760` train / `445` test on Marketing) and thresholds learned strictly on training data.
     - `src/evaluation_metrics.py` + `src/revalidate_benchmark.py`: Shared evaluator fixing class-deficient `NaN` handling (no fake `0.50` AUC placeholders), full out-of-support TVD, raw correlation RMSE alongside Frobenius norm, and **5-seed retrospective matched-N revalidation** with equal `schema_only` vs. `same_empirical_rule_filter` arms (`outputs/tables/retrospective_summary.csv`).
     - `src/manual_experiment.py` + `configs/manual_models.json`: Provenance-tracked manual chat prompt export & response import CLI for evaluating paid chat models (`GPT`, `Claude`, `Gemini`, `Kimi`, `Qwen`) without API billing, including `--without-rules` explicit-rule ablation!
     - `configs/product_experiment.json` + `configs/dataset_candidates.json`: Formal protocol & vetted dataset candidates for true **unseen-product generalization**.

> **CRITICAL RULE FOR CONTINUATION:** Treat `outputs/Final_Research_Paper.pdf` and `outputs/Interim_Demo_Technical_Report.pdf` as **historical `v1` exploratory snapshots**. Do **NOT** present `v1` numbers as final revised conclusions until fresh `v2` LLM collections and/or product-linked human evaluations are completed and the paper is rebuilt dynamically from the `v2` CSV tables!

---

## 2. Complete Repository Map

```text
├── configs/
│   ├── models.json                      # OpenRouter API registry (3 free + paid Kimi K2.5, Qwen3-235B, Qwen3-32B, Gemini 2.5 Flash)
│   ├── manual_models.json               # Manual chat model roster (GPT, Gemini, Claude, Kimi, Qwen web surfaces)
│   ├── schemas.json                     # Canonical strict validation schemas (types, ranges, allowed categories)
│   ├── product_experiment.json          # Unseen-product / cross-sector generalization protocol
│   └── dataset_candidates.json          # Vetted product-linked human datasets (Vacuum Two-Stage Choice, Open e-commerce 1.0)
├── data/
│   ├── raw/                             # 5 real human datasets (marketing, framingham, airline + backup: telco_churn, adult_census)
│   ├── processed/                       # Historical v1 splits (see outputs/known_data_v2/data/processed/ for corrected zero-overlap splits!)
│   ├── synthetic_stage1/                # Historical v1 classical synthetic CSVs
│   ├── synthetic_llm/                   # Historical v1 OpenRouter LLM CSVs (27 runs across 3 models x 3 domains x 2 regimes)
│   └── cache/                           # [GITIGNORED] Raw cached API JSONs
├── docs/
│   ├── ResearchPapers/                  # 10 verified peer-reviewed / arXiv PDFs + LITERATURE_MATRIX.md
│   └── plans/                           # [GITIGNORED] Private owner notes (excluded from GitHub)
├── notebooks/
│   ├── 01_DataAudit_Cleaning.ipynb      # Marketing EDA, Tukey k=3.0 cleaning, demographic vs behavioral logistic regression
│   ├── 02_Stage1_Synthesis.ipynb        # Interim 5-model classical tabular synthesis benchmark
│   ├── 03_MultiDomain_Baselines.ipynb   # Framingham + Airline cleaning & N=300 classical baselines
│   ├── 04_OpenRouter_LLM_Synthesis.ipynb# OpenRouter multi-model R1/R2 CSV synthesis
│   └── 05_Unified_Benchmark_and_SSR.ipynb # Unified benchmark + exploratory Maier SSR ablation
├── outputs/
│   ├── PROJECT_REVIEW.txt               # Full Dec 1 research & statistical audit (MUST READ FIRST!)
│   ├── IMPLEMENTATION_STATUS.txt        # Exact Dec 1 v2 implementation status & remaining gaps
│   ├── known_data_v2/                   # Fresh zero-overlap corrected known-data splits, classical outputs, tables & figures
│   ├── manual_experiments/              # Exported manual chat prompt tasks + provenance manifests
│   ├── tables/
│   │   ├── schema_validation_audit.csv  # Strict v2 field-by-field validation audit across all saved synthetic CSVs
│   │   ├── retrospective_summary.csv    # 5-seed retrospective matched-N revalidation (schema_only vs same_empirical_rule_filter)
│   │   ├── retrospective_matched_draws.csv
│   │   ├── unified_final_benchmark.csv  # Historical v1 matched-cap benchmark
│   │   ├── ssr_ablation_results.csv     # Historical v1 exploratory SSR binary-outcome scoring
│   │   └── llm_generation_summary.csv   # Historical v1 generation summary
│   ├── figures/                         # All diagnostic & paper figures (fig_paper_1..4.png)
│   ├── Final_Research_Paper.pdf         # Historical v1 11-page NeurIPS/JMLR paper snapshot
│   └── Interim_Demo_Technical_Report.pdf# Historical v1 interim report snapshot
├── src/
│   ├── research_controls.py             # Shared strict schema validator, parser, cache fingerprinting, API-off guard
│   ├── benchmark_domains.py             # Shared domain configs & invariant evaluators
│   ├── evaluation_metrics.py            # Corrected shared evaluator (NaN for class-deficient AUC, full-support TVD, Corr RMSE, DCR)
│   ├── run_known_data.py                # Reproducible zero-overlap known-data pipeline (-> outputs/known_data_v2/)
│   ├── revalidate_benchmark.py          # Offline 5-seed matched-N retrospective revalidation
│   ├── manual_experiment.py             # CLI to export blinded prompts & import/evaluate manual chat responses
│   ├── build_final_paper_pdf.py         # ReportLab compiler for Final_Research_Paper.pdf
│   └── build_report_pdf.py              # ReportLab compiler for Interim_Demo_Technical_Report.pdf
├── tests/
│   └── test_research_controls.py        # Unit tests for schema validation, overlap checks, and metrics
├── .env.example                         # Template for local .env (NEVER commit real .env!)
├── requirements.txt                     # Pinned/core Python dependencies
├── HANDOVER.md                          # This complete handover document
└── README.md                            # Repository overview
```

---

## 3. Environment & Quick Commands

### Setup
```bash
pip install -r requirements.txt
# Copy .env.example -> .env and add your own OPENROUTER_API_KEY only if running live API calls
```

### Verify All `v2` Research Controls & Unit Tests
```bash
python -m unittest discover -s tests -v
```

### Re-run Corrected Known-Data Classical Pipeline (`outputs/known_data_v2/`)
```bash
python -m src.run_known_data
```

### Re-run 5-Seed Offline Retrospective Revalidation
```bash
python -m src.revalidate_benchmark
```

### Export / Import Manual Chat Experiments (For Paid Subscriptions Without API Access)
```bash
# 1. Export a clean blinded prompt + provenance manifest (add --without-rules for rule-instruction ablation!)
python -m src.manual_experiment export --domain marketing --regime r1_zeroshot --rows 120 --model-label "Kimi K2.5" --effort high
python -m src.manual_experiment export --domain framingham --regime r1_zeroshot --rows 120 --model-label "Qwen3-235B" --effort high --without-rules

# 2. Paste prompt.txt into your chat interface (web search & memory disabled), save raw reply to response.txt, then import & score:
python -m src.manual_experiment import --manifest outputs/manual_experiments/<UUID>/manifest.json --response path/to/response.txt
```

### OpenRouter API Notes (When University Credits Arrive)
- OpenRouter base URL: `https://openrouter.ai/api/v1` (OpenAI-compatible).
- `configs/models.json` already registers paid `moonshotai/kimi-k2.5`, `qwen/qwen3-235b-a22b-2507`, `qwen/qwen3-32b`, and `google/gemini-2.5-flash`.
- **Reasoning-model quirk:** NVIDIA Nemotron models accept `{"reasoning": {"enabled": false}}`, whereas Baidu `ernie-5.5-flash-preview:free` mandates reasoning (`HTTP 400` if disabled) and requires `{"reasoning": {"effort": "low"}}` + `max_tokens >= 16384`.
- **Always** hash prompt + model + temperature + training-split hash via `cache_fingerprint()` (`src/research_controls.py`) so altered prompts never silently reuse stale cache entries.

---

## 4. Verified Results Snapshot (Distinguishing `v2` Corrected vs. `v1` Historical)

### A. Corrected Zero-Overlap Known-Data Results (`outputs/known_data_v2/`, Dec 1, 2026)
- **Marketing Split (Zero Modeled-Profile Overlap: `1,760` Train / `445` Test; IQR cutoffs learned on train only):**
  - Demographics Only Logistic Regression AUC: **`0.700`**
  - Demographics + Behavioral Features AUC: **`0.823`** *(confirms behavioral features remain strongly predictive after fixing split overlap)*
- **Classical Generators on Corrected Marketing Split (`N = 1,760`):**
  - `0. Naive Independent`: KS `0.984`, 2D Corr Err `7.21`, 6-Cat SZ `10.34%`, TSTR AUC **`0.358`** (`43.5%` retention)
  - `1. Stratified Sampler`: KS `0.979`, 2D Corr Err `1.86`, 6-Cat SZ `0.23%`, TSTR AUC **`0.582`** (`70.6%`)
  - `2. Gaussian Copula`: KS `0.986`, 2D Corr Err `1.76`, 6-Cat SZ `0.57%`, TSTR AUC **`0.811`** (`98.5%`)
  - `3. Bayesian Network`: KS `0.981`, 2D Corr Err `2.24`, 6-Cat SZ `0.68%`, TSTR AUC **`0.676`** (`82.1%`)
  - `4. Custom Tabular VAE`: KS `0.920`, 2D Corr Err `1.59`, 6-Cat SZ **`0.00%`**, TSTR AUC **`0.793`** (`96.3%`)

### B. Strict Schema Validation Audit of Historical `v1` LLM Runs (`outputs/tables/schema_validation_audit.csv`)
Running strict field/range/binary validation exposed critical silent failures missed by the `v1` parser:
- `framingham | nemotron_3_5_light | r1_zeroshot`: **`49 / 50` rows rejected** (`male` values outside `{0, 1}`, up to `120`!) — only `1` genuinely valid row!
- `marketing | nemotron_3_5_light | r1_zeroshot`: **`71 / 139` rows rejected** (`Age`, `Income`, `MntSweetProducts`, `NumStorePurchases`, `NumWebVisitsMonth` out of bounds).
- `marketing | nemotron_ultra_550b | r2`: `6 / 146` rejected (`NumStorePurchases` out of bounds).
- `framingham | ernie_5_5_flash | r1_zeroshot`: `5 / 120` rejected (`age` out of `[32, 70]`).
- `airline | nemotron_3_5_light | r1_zeroshot`: only `3` parsed rows total.
- **Takeaway:** Always report **valid-row yield after strict schema validation** as a first-class metric!

### C. Retrospective 5-Seed Equal-Filter Revalidation (`outputs/tables/retrospective_summary.csv`)
Evaluating saved synthetic tables with **5 matched real-subsample draws** and comparing **`schema_only`** vs. **`same_empirical_rule_filter`** (giving classical models the exact same empirical rule filter as R2 LLMs!):
- **Airline (`N=150`):** `Gaussian Copula (filtered)` **`0.889 ± 0.011`** (`Brier 0.137`) & `Custom Tabular VAE` **`0.881 ± 0.007`** (`Brier 0.135`) outperform `Nemotron-550B R1` (`0.859 ± 0.006`, `Brier 0.160`) and `ERNIE-5.5 R1` (`0.834`, `Brier 0.207`).
- **Framingham (`N=150`):** `Bayesian Network (schema_only)` (`0.647 ± 0.031`, `Brier 0.136`), `Gaussian Copula (filtered)` (`0.627 ± 0.032`, `Brier 0.129`), `Nemotron-550B R1` (`0.648 ± 0.011`, `Brier 0.144`), and `ERNIE-5.5 R1` (`0.681`, `N=115`, `Brier 0.163`) cluster closely once sampling uncertainty is shown—proving **single-run differences do NOT establish a reliable universal winner**, while classical models maintain tighter probability calibration (lower Brier) and far tighter 2D correlations!
- **Marketing (`N=150`, overlap-cleaned test):** `Custom Tabular VAE` (`0.730 ± 0.015`, `Brier 0.143`) matches `Nemotron-3.5L R2` on AUC (`0.733`), **but** `Nemotron-3.5L R2` has terrible calibration (`Brier 0.443`, `58.9%` prevalence error!) — proving why AUC must never be evaluated without Brier & prevalence error.

### D. Exploratory SSR Pilot (`outputs/tables/ssr_ablation_results.csv` — `v1` Historical)
- Binary ROC-AUC on `N=40` held-out real profiles: Airline (`Direct 0.853` vs. `SSR 0.732`), Marketing (`Direct 0.772` vs. `SSR 0.745`).
- **Honest Audit Finding:** Having more unique continuous float values (`39` vs. `5`) is mechanically expected when taking continuous expectations vs. integers—and on Marketing, SSR actually had *lower* std (`0.665` vs `1.224`) and *lower* bin entropy (`1.297` vs `1.464`). Do **not** claim SSR improves human realism until validated against **real human 5-point Likert histograms**!

---

## 5. Exact Literature Map (All 10 PDFs Verified in `docs/ResearchPapers/`)

1. **Xu et al. (NeurIPS 2019)** — `CTGAN_Xu_NeurIPS2019.pdf`: Tabular deep generation & TSTR efficacy (note: our neural baseline is a *Custom Tabular VAE*, not the exact SDV/CTGAN reference TVAE with VGM mode-specific normalization).
2. **Borisov et al. (ICLR 2023)** — `GReaT_Borisov_ICLR2023.pdf`: LLM tabular text serialization.
3. **Seedat et al. (ICML 2024)** — `CuratedLLM_Seedat_ICML2024.pdf`: Inspiration for post-generation curation (note: ours is deterministic rule-based curation, not training-dynamics CLLM).
4. **Argyle et al. (*Political Analysis*, 2023)** — `OutOfOneMany_Argyle_2023.pdf`: Silicon sampling & algorithmic fidelity.
5. **Bisbee et al. (*Political Analysis*, 2024)** — `synthetic-replacements-for-human-survey-data-the-perils-of-large-language-models (1).pdf`: Variance collapse & prompt sensitivity audit.
6. **Cheng, Piccardi, & Yang (2023)** — `CoMPosT_MyraCheng.pdf`: Caricature in LLM simulations (note: duplicate rate alone does not implement full CoMPosT individuation/exaggeration).
7. **Sun et al. (2024)** — `Sun_RandomSiliconSampling_2024.pdf`: Random marginal persona sampling.
8. **Ge et al. (2024)** — `PersonaHub_Ge_2024.pdf`: Persona-driven diversity prompting.
9. **Wang, Morgenstern, & Dickerson (2024)** — `Wang_BehavioralContext_2024.pdf` (`arXiv:2402.01908`): *Large language models that replace human participants can harmfully misportray and flatten identity groups* (corrected title!).
10. **Maier et al. (2025)** — `AI_Research_maier.pdf` (`arXiv:2510.08338`): Semantic Similarity Rating (SSR) for Likert purchase intent distributions.

---

## 6. Prioritized Roadmap & Concrete Next Steps to Complete Project Goals

Follow this exact priority order so every claim in the final defense is statistically airtight (aligned with `outputs/PROJECT_REVIEW.txt` and `outputs/IMPLEMENTATION_STATUS.txt`):

### Phase 1 — Fresh, Unconfounded LLM Collections on Corrected `v2` Splits (Highest Priority!)
1. **Run Controlled Explicit-Rule Ablation (`--without-rules` vs. `--with-rules`):**
   - Collect fresh LLM responses on the corrected zero-overlap `outputs/known_data_v2/data/processed/` splits **both with and without explicit domain-rule instructions** (using `src/manual_experiment.py` for paid chat models like **Kimi**, **Qwen**, **Claude**, **Gemini**, **GPT** — OR via OpenRouter API once university credits arrive!).
   - This directly resolves Confound C: proving how much constraint compliance comes from **intrinsic LLM world knowledge** vs. **explicit prompt instructions**.
2. **Isolate Regime 2 Factors (Clean Information-Budget Ablation):**
   - Separate the 3 ingredients currently bundled inside R2:
     - `R1a`: Schema-only (no explicit domain rules)
     - `R1b`: Schema + explicit domain rules
     - `R2a`: Schema + 5 real seed rows (scale calibration only)
     - `R2b`: `R2a` + persona seeds + target prevalence + rule-based curation
   - Report **both pre-curation and post-curation** metrics, and apply the **exact same empirical rule filter** to classical baselines (`Gaussian Copula`, `Bayesian Network`, `Custom Tabular VAE`) so comparisons are 100% fair!
3. **Repeated Independent Generator Seeds & Uncertainty Quantification:**
   - Run **at least 3–5 independent generator seeds** (for both classical generators AND fresh LLM calls — not just subsampling 1 fixed synthetic table!) and report **mean ± 95% bootstrap CI** (with test-set bootstrap uncertainty / DeLong AUC comparisons) at **strictly matched $N = 300\text{–}500$** valid rows per cell.

### Phase 2 — True Unseen-Product Generalization Validation (Answers Instructor's Core Question!)
1. **Download Product-Linked Human Ground Truth (`configs/dataset_candidates.json`):**
   - **Primary Candidate:** *Survey Data on Customer Two-Stage Decision-Making Process in Household Vacuum Cleaner Market* (`doi:10.18738/T8/SPJSLI` — CC0, real demographics + real product attributes + consideration sets & choices).
   - **Cross-Sector Secondary Candidate:** *Open e-commerce 1.0* (`doi:10.7910/DVN/YGLYDY` — Nature Scientific Data 2024, linked demographics + multi-category product purchases).
   - *(Note: automated API fetches returned HTTP 403; download manually via browser from Dataverse and verify license before integrating under `data/raw/`).*
2. **Execute the Unseen-Product Holdout Protocol (`configs/product_experiment.json`):**
   - Split by **`product_id`** (holding out unseen products/sectors), evaluate identical profiles across models, and compare `demographics_only` vs. `demographics_and_behavior` on human rating distribution error, Brier score, product ranking correlation, subgroup error, and valid-row yield.

### Phase 3 — Methodological Upgrades & Stronger Benchmarks
1. **Upgrade Classical & Downstream Baselines:**
   - Add **non-linear TSTR classifiers (`XGBoost` / `LightGBM` / `RandomForest`)** alongside Logistic Regression in `src/evaluation_metrics.py` so utility isn't limited to a single linear model.
   - Optionally benchmark reference **SDV `TVAE` / `CTGAN`** (with VGM mode-specific normalization) alongside our `Custom Tabular VAE` if making direct Xu et al. claims.
   - Upgrade **DCR privacy/memorization audit** to mixed-type distance (numeric + categorical Hamming) checking **5th-percentile tail distances** and **exact/near matches against both the 5 few-shot seeds and full training set** (compared to real holdout test-to-train baseline).
2. **Fix & Properly Validate Maier et al. (2025) SSR (Only If Keeping SSR as a Core Claim):**
   - Validate SSR against **real human 1–5 Likert distributions** (e.g., predicting held-out Airline passengers' actual 1–5 `Seat comfort` / `On-board service` ratings, or real product-intent Likert scales in the Vacuum dataset), comparing aggregate predicted PMFs against real human 1–5 histograms via **1D KS & Earth Mover's Distance (Wasserstein)**.
   - Use a stronger embedding model (`text-embedding-3-small` or local `BAAI/bge-large-en-v1.5`), average across multiple anchor phrasing sets (as in Maier et al. Section 3), and calibrate temperature $\tau$ on a separate validation split!
3. **Explore Hybrid "Best-of-Both-Worlds" Synthesis:**
   - Address R2 variance shrinkage (`Var Ratio ≈ 0.83`) via tail-oversampled persona seeding / temperature tuning, OR combine **Domain-Constrained Copula** (for in-domain covariance) with **LLM semantic schema priors** (for unseen columns/domains).

### Phase 4 — Data-Driven Final Paper Regeneration (Zero Hardcoded Numbers!)
1. Refactor `src/build_final_paper_pdf.py` so **every table cell and summary statistic is loaded directly from `outputs/tables/*.csv`** (eliminating manual transcription drift like the `2,205` vs `2,206` mismatch caught in the audit).
2. Update author names, fix the Wang et al. citation & method names (`Custom Tabular VAE`, `Stratified Sampler`, `Rule-Based Curation`), report explicit-rule controls and uncertainty bars, and regenerate `outputs/Final_Research_Paper.pdf` once Phase 1–2 experiments finish!
