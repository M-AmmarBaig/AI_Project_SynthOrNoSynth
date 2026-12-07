> Post-review status (2026-12-01): The matrix below is a historical design record,
> not a claim of exact replications. The neural baseline is a custom tabular VAE;
> curation uses engineering rules; duplicates are not CoMPosT's caricature metric.
> The Wang paper concerns misrepresentation and flattening of identity groups.
> Our demographic-versus-behavior regression is our own observational baseline,
> not a replication of an LLM behavioral-context intervention. SSR is exploratory
> binary-outcome scoring without human five-level target distributions.

# Literature Traceability Matrix (`docs/ResearchPapers/`)

This document maps every research paper stored in `docs/ResearchPapers/` directly to the **exact baselines, architectures, hypotheses, and evaluation metrics** implemented in our project. No paper is stored here as decorative citation—each entry specifies both **what we actively use** and **what falls outside our scope**.

---

## Quick Reference Map

| # | Paper (Short Name) | Venue / Year | Role in Our Pipeline | Exact Implementation Location |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Xu et al.** (`CTGAN / TVAE`) | NeurIPS 2019 | Classical deep tabular baseline (**TVAE**) + **TSTR** ML efficacy protocol | `Notebook 2` & `Notebook 3` (Statistical Baselines) |
| **2** | **Borisov et al.** (`GReaT`) | ICLR 2023 | Foundational justification for **LLM text-to-tabular synthesis** & serialization | `Notebook 4` (Schema-to-Text LLM Generator) |
| **3** | **Seedat et al.** (`Curated LLM / CLLM`) | ICML 2024 | **Few-Shot Seed + Post-Generation Curation/Filtering** paradigm (Regime 2) | `Notebook 4` & `Notebook 5` (Guided + Curated LLM) |
| **4** | **Argyle et al.** (`Out of One, Many`) | Political Analysis 2023 | Foundational **Silicon Sampling** baseline (demographic conditioning) | `Notebook 4` (Demographic-Only LLM Baseline) |
| **5** | **Bisbee et al.** (`Perils of LLMs`) | Political Analysis 2024 | **Variance Collapse** diagnostic metric ($\sigma_{\text{syn}} / \sigma_{\text{real}}$) & prompt sensitivity audit | `Notebook 5` (Unified Evaluation Harness) |
| **6** | **Cheng et al.** (`CoMPosT`) | arXiv 2023 | **Algorithmic Caricature / Stereotyping** & persona repetition audit | `Notebook 5` (Diversity / Caricature Diagnostics) |
| **7** | **Sun et al.** (`Random Silicon Sampling`) | arXiv 2024 | Sampling marginal demographic seeds to combat LLM mode collapse | `Notebook 4` (Persona-Seeded Micro-Batching) |
| **8** | **Ge et al.** (`Persona Hub`) | arXiv 2024 | **Persona-Driven Synthesis** to scale diversity across arbitrary schemas | `Notebook 4` (Diversified Persona Injection) |
| **9** | **Wang et al.** (`Misportrayal & Flattening`) | Nature MI / arXiv 2024 | Identity-group flattening & misportrayal warning when replacing human participants with LLMs | Part A Behavioral Ablation framing & Limitations |
| **10** | **Maier et al.** (`Semantic Similarity Rating`) | arXiv 2025 | **Future Work only on `final`** *(SSR was exploratory in historical `main`, not implemented on `final`)* | Discussion / Future Work (Part B calibration) |
| **11** | **Hegselmann et al.** (`TabLLM`) | AISTATS 2023 (`arXiv:2210.10723`) | Zero-/few-shot **LLM tabular classification** via row serialization — directly grounds **Part B** & **Behavioral Feature Ablation** | `experiments/part_b_pilot/` & `part_a_behavioral_ablation.csv` |
| **12** | **Peeperkorn et al.** (`Temperature & Creativity`) | ICCC 2024 (`arXiv:2405.00492`) | Shows sampling **temperature** is a blunt knob trading off repetition vs. structural incoherence — directly grounds **Nemotron Temperature Ablation** | `src/run_nemotron_temp_ablation.py` & `nemotron_temperature_ablation.csv` |
| **13** | **Renze & Guven** (`Sampling Temperature`) | EMNLP 2024 Findings (`arXiv:2402.05201`) | Contrast baseline: `T ∈ [0, 1]` showed minimal effect on single-answer problem solving, whereas our study shows strong effects on **distributional calibration, duplicates, and correlations** | Temperature Ablation Discussion |

*(Additional foundational citations used in IEEE References without local PDFs: **Patki, Wedge, & Veeramachaneni**, IEEE DSAA 2016, "The Synthetic Data Vault" for Gaussian Copula; **Zhang et al.**, ACM TODS 2017, "PrivBayes" for Bayesian Networks; **Brier**, Monthly Weather Review 1950, for Brier score.)*

---

## Detailed Paper-by-Paper Breakdown

### Pillar A: Classical & LLM Tabular Data Synthesis

#### 1. Xu et al. (NeurIPS 2019) — *Modeling Tabular Data using Conditional GAN*
- **File:** `CTGAN_Xu_NeurIPS2019.pdf` (`arXiv:1907.00503`)
- **Core Contribution:** Introduced CTGAN and TVAE for mixed-type tabular data with non-Gaussian continuous columns and imbalanced categorical columns; popularized the **Train-on-Synthetic, Test-on-Real (TSTR)** Machine Learning Efficacy benchmark.
- **What We Actually Use:**
  1. Our **Method 4 (Deep TVAE)** in-domain statistical baseline (`Notebook 2` & `Notebook 3`).
  2. The **TSTR downstream ROC-AUC** protocol (training classifiers strictly on synthetic rows and evaluating on untouched real test splits).
  3. Diagnosis of why continuous zero-inflated spending columns cause KL-regularized VAEs to smooth 1D marginals (`1D KS = 0.924` vs. Copula `0.980`).
- **What We Do NOT Use:** We do not train full CTGAN with PacGAN/WGAN-GP across every dataset due to training instability at small $N$ ($N \approx 300\text{–}1,764$); TVAE represents the Xu et al. deep tabular family in our benchmark.

#### 2. Borisov et al. (ICLR 2023) — *Language Models are Realistic Tabular Data Generators (GReaT)*
- **File:** `GReaT_Borisov_ICLR2023.pdf` (`arXiv:2210.06280`)
- **Core Contribution:** Showed that autoregressive Transformer LMs can model joint tabular distributions by serializing rows into natural-language `feature: value` text sequences and generating new rows conditioned on arbitrary feature subsets.
- **What We Actually Use:**
  1. The **core architectural paradigm** justifying why LLMs can replace schema-locked classical generators via structured text/JSON serialization.
  2. Evaluation protocol comparing LLM-generated tables directly against classical tabular generators on marginal fidelity, correlation preservation, and downstream ML utility.
- **What We Do NOT Use:** GReaT fine-tunes a small GPT-2 model per dataset (which re-introduces single-dataset lock-in). Instead, we evaluate **in-context Zero-Shot and Few-Shot frontier LLMs** (`Qwen`, `Llama`, `Gemini`, `Kimi K2`) so our generator stays 100% schema-agnostic without per-dataset weight fine-tuning.

#### 3. Seedat et al. (ICML 2024) — *Curated LLM: Synergy of LLMs and Data Curation for Tabular Augmentation in Low-Data Regimes*
- **File:** `CuratedLLM_Seedat_ICML2024.pdf` (`arXiv:2312.12112`)
- **Core Contribution:** Demonstrated that raw LLM tabular generations contain noisy, out-of-distribution, or low-utility rows—and that pairing few-shot LLM synthesis with **principled post-generation curation/filtering** yields major gains in low-data regimes.
- **What We Actually Use:**
  1. Direct theoretical grounding for our **Regime 2 (Few-Shot / Metadata-Anchored + Curated LLM Generation)** vs. **Regime 1 (Raw Zero-Shot LLM)**.
  2. Post-generation curation rules: filtering out schema violations, domain invariant failures (`sysBP <= diaBP`, `Income < $30k` structural zeros), and near-duplicate memorization rows.
- **What We Do NOT Use:** Full CLLM neural training-dynamics confidence scoring (requires iterative neural retraining per candidate sample); we adapt the curation principle using **domain-invariant and distributional curation filters** that generalize cleanly across domains.

---

### Pillar B: Human Simulation, Failure Modes & Diversity Engineering

#### 4. Argyle et al. (*Political Analysis*, 2023) — *Out of One, Many: Using Language Models to Simulate Human Samples*
- **File:** `OutOfOneMany_Argyle_2023.pdf` (`arXiv:2209.06899`)
- **Core Contribution:** Coined **"algorithmic fidelity"** and demonstrated that conditioning LLMs on human demographic backstories creates "silicon samples" that mirror subgroup survey correlations.
- **What We Actually Use:**
  1. Serves as the foundational **Silicon Sampling paradigm** and historical motivation for demographic persona conditioning in our literature review and baseline design.
- **What We Do NOT Use:** GPT-3 completions on ANES US election surveys; we extend evaluation beyond political opinion polls to multi-domain behavioral, clinical, and service-experience tables.

#### 5. Bisbee et al. (*Political Analysis*, 2024) — *Synthetic Replacements for Human Survey Data? The Perils of Large Language Models*
- **File:** `synthetic-replacements-for-human-survey-data-the-perils-of-large-language-models (1).pdf`
- **Core Contribution:** Audited Argyle-style silicon sampling and proved that LLM synthetic respondents suffer from severe **variance collapse** (much narrower spread than real humans), sensitivity to prompt wording, and distorted subgroup correlations.
- **What We Actually Use:**
  1. Our primary LLM failure diagnostic: **Variance Ratio ($\sigma_{\text{syn}} / \sigma_{\text{real}}$)** computed across all continuous/ordinal features to directly quantify variance collapse per LLM model (`Qwen` vs. `Llama` vs. `Gemini` vs. `Kimi`).
  2. Multi-model comparison hypothesis: testing whether variance collapse is universal across Western and Chinese open-weight LLM ecosystems.

#### 6. Cheng, Piccardi, & Yang (2023) — *CoMPosT: Characterizing and Evaluating Caricature in LLM Simulations*
- **File:** `CoMPosT_MyraCheng.pdf` (`arXiv:2310.11501`)
- **Core Contribution:** Formalized **caricature** in LLM human simulations—showing that LLMs collapse complex human identities into exaggerated, repetitive demographic stereotypes.
- **What We Actually Use:**
  1. **Diversity & Stereotype Audit** in our unified scorecard: measuring **Exact/Near-Duplicate Rate**, **Unique Value Entropy Ratio**, and **Round-Number / Mode Clustering** (e.g., checking whether an LLM repeatedly outputs `Income = $50,000` or identical stereotypical archetypes).

#### 7. Sun et al. (2024) — *Random Silicon Sampling*
- **File:** `Sun_RandomSiliconSampling_2024.pdf` (`arXiv:2402.18144`)
- **Core Contribution:** Analyzed how sampling persona attributes randomly from population marginals vs. joint distributions affects synthetic population realism.
- **What We Actually Use:**
  1. Directly explains why **Method 0 (Naive Independent Sampling)** fails (`9.75%` structural zeros, `0.434` TSTR AUC in our Interim Demo) and motivates conditioning LLM micro-batches on diverse, non-repetitive persona seeds rather than repeating a single unseeded prompt.

#### 8. Ge et al. (2024) — *Scaling Synthetic Data Creation with 1,000,000,000 Personas (Persona Hub)*
- **File:** `PersonaHub_Ge_2024.pdf` (`arXiv:2406.20094`)
- **Core Contribution:** Showed that injecting diverse persona descriptions into LLM prompts breaks autoregressive repetition and unlocks diverse, realistic synthetic data across arbitrary tasks.
- **What We Actually Use:**
  1. The **Persona-Seeded Diversification mechanism** in `Notebook 4`: injecting distinct short persona archetypes into each micro-batch request so that OpenRouter LLMs generate varied, realistic humans instead of repeating the same average profile.

---

### Pillar C: Behavioral Grounding & Subjective Survey Elicitation

#### 9. Wang, Morgenstern, & Dickerson (2024) — *Large language models that replace human participants can harmfully misportray and flatten identity groups*
- **File:** `Wang_BehavioralContext_2024.pdf` *(filename retained for historical path compatibility; `arXiv:2402.01908`)*
- **Core Contribution:** Demonstrated that replacing human study participants with demographically prompted LLMs can harmfully misportray and flatten identity groups, collapsing within-group human diversity into essentialized stereotypes.
- **What We Actually Use:**
  1. Motivates our critique of demographic-only persona simulation and supports auditing within-group spread and stereotyping.
  2. *Attribution Note (2026-12-01 Audit):* Our Notebook 1 / `known_data_v2` Logistic Regression comparison (Demographics Only vs. Demographics + Behavioral features: `0.700 -> 0.823` AUC on the corrected zero-overlap split; `0.764 -> 0.874` on historical v1) is **this project's own empirical predictive observation** on retail customer data, not a direct replication of Wang et al.'s identity-flattening intervention.
- **What We Do NOT Use:** We do not claim tabular logistic regression establishes causal LLM persona effects.

#### 10. Maier et al. (2025) — *LLMs Reproduce Human Purchase Intent via Semantic Similarity Elicitation of Likert Ratings*
- **File:** `AI_Research_maier.pdf` (`arXiv:2510.08338`)
- **Core Contribution:** Proved that asking LLMs directly for 1–5 integer Likert scores compresses ratings toward neutral/extreme stereotypes. Introduced **Semantic Similarity Rating (SSR)**: elicit a free-text opinion from the LLM persona, embed it alongside 5 Likert anchor statements, and map cosine similarities to a calibrated probability mass function $p(r) \in \Delta^4$.
- **What We Actually Use:**
  1. Implemented specifically on **subjective survey/intent columns** where SSR mathematically applies: **Airline Passenger Satisfaction Likert ratings (`1–5`)** and **Marketing Campaign Purchase Intent (`Response`)**.
- **What We Do NOT Use:** We explicitly **do not** force SSR onto objective physiological or arithmetic columns (e.g., `sysBP`, `BMI` in Framingham Heart)—keeping our methodology scientifically sound.
