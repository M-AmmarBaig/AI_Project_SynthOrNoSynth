# SynthOrNoSynth — Synthetic Human Populations and Unseen-Product Evaluation

## 1. Project objective

Investigate whether prompted large language models (LLMs) can generate realistic synthetic human populations compared with classical tabular generators, and whether these populations can support reliable consumer-response predictions for previously unseen products.

The practical motivation is virtual market research: for example, testing purchase interest in a new perfume at a given price and availability before launch. Such predictions must be validated against real human responses before being treated as market evidence.

## 2. Simplified scope

Retain the original research objectives, datasets, five classical generators, ten literature-review papers and corrected v2 research controls. Reduce the active LLM roster to three. Reuse existing code and compatible results instead of rebuilding the repository from scratch.

### Datasets

| Dataset | Role |
|---|---|
| Retail Marketing | Part A: consumer demographics, behavior and campaign response |
| Framingham Clinical Cardiovascular Cohort | Part A: clinical and physiological data |
| Airline Passenger Satisfaction | Part A: service experience and Likert ratings |
| Telco Customer Churn | Original backup dataset; retained, not routinely benchmarked |
| Adult Census | Original backup dataset; retained, not routinely benchmarked |
| Vacuum Two-Stage Choice | Original primary Part B candidate; acquisition and inspection pending |
| Open e-commerce 1.0 | Original secondary Part B candidate; acquisition and inspection pending |

### Classical generators (unchanged)

1. Naive Independent Sampler
2. Stratified Sampler
3. Gaussian Copula
4. Discrete Bayesian Network
5. Custom Tabular VAE

### LLMs (three only)

| Model | Execution | Cost target |
|---|---|---|
| GPT via ChatGPT Free | Manual prompt export and response import | Free |
| Qwen | Automated API, preferably Groq | Free tier |
| NVIDIA Nemotron-3 Ultra 550B | Automated OpenRouter API | Free tier |

The original Nemotron configuration uses `nvidia/nemotron-3-ultra-550b-a55b:free`. Verify that this endpoint remains available before running. Select an available free Qwen endpoint and record its exact ID. Record the actual ChatGPT model label, if exposed, and any settings or routing limitations. Do not invent version identifiers. No paid calls or automatic paid fallback. Only ChatGPT requires manual prompting.

## 3. Part A — Known-data synthetic population benchmark

**Question:** How well do LLMs reproduce real human data relative to classical generators under explicitly documented information budgets?

1. Reuse the corrected v2 training and holdout splits; fit preprocessing and empirical constraints on training data only.
2. Reuse the five classical implementations and their corrected outputs wherever compatible with the final protocol.
3. Run the three LLMs on all three primary datasets under the original two regimes:
   - **R1 — Zero-shot:** schema and documented instructions, without training examples.
   - **R2 — Few-shot + persona-seeded + rule-based curation:** training-only examples, diverse persona seeds and separately recorded curation.
4. Use identical prompt content across LLMs within each condition; record model, provider, settings, prompts, run IDs and response provenance.
5. Apply strict schema validation to all generators. Report raw valid-row yield and compare schema-only outputs and equally rule-filtered outputs separately. Retain rejected-row records. Preserve the original explicit-rule ablation where feasible to distinguish instructed compliance from spontaneous compliance.
6. Evaluate against the same held-out real data with matched sample sizes. Report actual sample sizes and use independent generation seeds where feasible. Repeated subsampling of a fixed output is not independent generation.

### Evaluation

- Valid-row yield and constraint violation rates.
- Marginal fidelity: KS similarity and total variation distance (TVD).
- Joint fidelity: correlation RMSE and structural-zero violations.
- Diversity: variance ratio, duplicates, clustering and subgroup spread.
- Downstream utility: train on synthetic, test on real (TSTR ROC-AUC); compare with real-data reference performance.
- Record undefined metrics as missing rather than substituting artificial scores.

The two-regime design yields **18 LLM dataset/regime combinations** and **15 classical dataset/method combinations**, before seeds and evaluation arms. R2 is a bundled strategy; it cannot isolate the effect of individual components without additional ablations.

## 4. Part B — Unseen-product consumer response simulation

**Question:** Can the selected LLMs reproduce human responses to products that were not used for calibration or prompt development?

### Workflow

1. Obtain and inspect the original product-linked human dataset candidates; start with Vacuum Two-Stage Choice. Confirm what outcomes and product features actually exist.
2. Define the population, sampling frame, geography, channel eligibility and purchase horizon supported by the data. Use demographic-only and demographic-plus-behavior profiles as paired conditions.
3. Split by product ID, with separate calibration and untouched test products. Test held-out sectors only if the available dataset supports this.
4. Present the same consumer profiles and product descriptions to all three LLMs. Include price, currency, availability and other supported features without exposing held-out human outcomes.
5. Compare direct numeric ratings with free-text elicitation and Semantic Similarity Rating (SSR) where matching human Likert outcomes exist. Fit any SSR calibration on calibration data only.
6. Compare predictions with real human responses using rating-distribution error, Brier score for appropriate probability/outcome pairs, product ranking, subgroup errors and valid yield. Record usage and cost.
7. Include a simple empirical reference predictor when the available training data permits it; this is a proposed additional control, not an existing result.

SSR remains relevant to subjective purchase intent, not objective physiological fields. A product with only choice/consideration labels cannot establish validity of five-point Likert distributions without additional human ratings.

### Example application: a new perfume

Inputs: product description, fragrance profile, price, target market and availability. Outputs: simulated interest distribution, estimated purchase intent, subgroup differences and reasons. These are hypothetical model outputs until independently validated for the relevant market. Success on vacuum cleaners alone does not establish accuracy for perfume or market-wide demand.

## 5. Literature review

Keep all ten original papers and `docs/ResearchPapers/LITERATURE_MATRIX.md`:

- Xu et al. (2019): conditional GAN tabular synthesis.
- Borisov et al. (2023): GReaT and language-model tabular generation.
- Seedat et al. (2024): curated LLM generation.
- Argyle et al. (2023): silicon sampling and demographic conditioning.
- Bisbee et al. (2024): variance collapse and survey simulation limitations.
- Cheng et al. (2023): caricature and stereotyping.
- Sun et al. (2024): random silicon sampling.
- Ge et al. (2024): persona-based diversification.
- Wang et al. (2024): misportrayal and flattening of identity groups.
- Maier et al. (2025): SSR for purchase intent.

The papers justify methodological choices; they are not evidence that the selected modern model versions have already been validated. Update the literature matrix's active model references to GPT, Qwen and Nemotron while preserving historical descriptions.

## 6. Repository and implementation plan

Keep the existing paths wherever possible to minimize changes and preserve Git history.

```text
AI_Project_SynthOrNoSynth/
├── README.md
├── HANDOVER.md
├── requirements.txt
├── .env.example
├── configs/                  # Three active LLMs, schemas, product protocol
├── data/                     # Original raw data and historical outputs
├── docs/ResearchPapers/      # Ten papers and literature matrix
├── notebooks/                # Existing notebooks, reused as appropriate
├── src/                      # Shared generation, validation and evaluation code
├── tests/                    # Existing research-control tests
└── outputs/
    ├── known_data_v2/        # Corrected splits and classical baselines
    ├── manual_experiments/   # ChatGPT prompts, responses and manifests
    ├── part_b/              # Proposed product experiments and provenance
    ├── tables/              # Benchmark CSVs
    └── figures/             # Diagnostic figures
```

Retain historical v1 artifacts, but exclude them from final v2 conclusions. Do not delete original data or overwrite historical results. Keep API keys and local caches out of Git.

### Existing commands

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.run_known_data
python -m src.revalidate_benchmark
```

Existing manual ChatGPT export example (120 rows is an example, not the final matched sample size):

```bash
python -m src.manual_experiment export --domain marketing --regime r1_zeroshot --rows 120 --model-label "ChatGPT Free" 
python -m src.manual_experiment import --manifest outputs/manual_experiments/<UUID>/manifest.json --response path/to/response.txt
```

Adapt the existing API generation workflow for the two selected providers. Any new unified runner or Part B commands must be implemented and tested before documenting them as executable. API calls remain off by default; enable them explicitly after checking free quotas.

## 7. Execution order and completion checklist

- [ ] Verify original files, corrected splits and classical results; run existing tests.
- [ ] Restrict active model configuration to GPT, Qwen and Nemotron; verify free API endpoints and quotas.
- [ ] Fix matched sample-size and seed policy based on available generation budgets; document any deviations from the original five-seed target (11, 23, 42, 67, 89).
- [ ] Generate standardized Part A prompts and collect fresh LLM outputs. Reuse existing Nemotron results only if prompt, split, schema and settings match the final protocol; otherwise keep them historical.
- [ ] Validate all outputs and run shared Part A evaluation.
- [ ] Obtain and inspect product-linked human outcomes for Part B. Start this acquisition early, in parallel with Part A.
- [ ] Run held-out product simulations and applicable direct-rating/SSR comparisons.
- [ ] Produce consolidated CSV tables, figures and limitations; rebuild the report only after experiments.

## 8. Current status and limitations

The original ZIP already contains corrected v2 known-data splits, classical baseline runs, strict schema validation, shared evaluation, manual response import and retrospective matched-N comparisons. The original audit reports that fresh independent LLM collections and independent generator seeds remain necessary. The original v1 Nemotron outputs are not automatically valid v2 results.

The original product dataset acquisition attempts returned HTTP 403. No product-linked human validation files had been integrated at the recorded status date. If access remains blocked, report Part B as an unvalidated prototype rather than substituting historical marketing campaign outcomes and claiming unseen-product prediction accuracy.

This README is a proposed implementation plan. No source code, datasets, model configurations or experimental results have been changed by creating it. Free endpoint availability, final sample counts and independent generation repetitions must be confirmed before execution.
