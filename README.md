# SynthOrNoSynth — Evaluating Frontier LLMs vs. Classical Tabular Generators

**Course:** CS 351 — Artificial Intelligence, Department of Computer Science, Habib University (December 2026)  
**Instructor:** Bushraa Muhammad Yousuf  
**Authors:** Muhammad Ammar Baig (`mb10030`), Humayun Shaikh (`hs09949`), Ahmad Ali (`sm09649`)

### Primary Deliverables
- **Editable Overleaf IEEE LaTeX Paper:** [`paper/overleaf_upload.zip`](paper/overleaf_upload.zip) ([`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), vector PDF figures in [`paper/figures/`](paper/figures/))
- **Interactive Animated Presentation Deck:** [`presentation/index.html`](presentation/index.html) (13-slide standalone offline HTML5 deck with chapter progress bar, soft cards, animated SVG/JS diagrams, and print-to-PDF support)
- **Complete Team Study Guide PDF:** [`report/Study_Guide.pdf`](report/Study_Guide.pdf) (end-to-end project guide covering datasets, models, all 10 metrics with worked examples, all 5 figures, limitations, and 12 Viva defense Q&As)
- **Archived Compiled IEEE Paper PDF:** [`report/Final_Research_Paper.pdf`](report/Final_Research_Paper.pdf)

---

## Core Finding: Generative vs. Discriminative Asymmetry

Across two contrasting human domains (**Retail Marketing** and **Airline Passenger Satisfaction**), five classical baselines (`Naive Independent`, `Stratified`, `Gaussian Copula`, `Bayesian Network`, `Deep TVAE`), and three frontier LLM families (`GPT-6 / GPT-6.2`, `Qwen3.8-Max`, `NVIDIA Nemotron 3 Ultra 550B`):

1. **Part A (Synthetic Population Generation, Matched `N = 295`):**
   - **Classical generators lead structural fidelity & dispersion:** `Gaussian Copula` and `Bayesian Networks` achieve `1D KS = 0.96–0.97`, `2D Corr Err = 1.1–2.1`, and mean absolute variance-ratio deviation `|VR − 1| = 0.02–0.06`, vs. `|VR − 1| = 0.12–0.59` across every LLM condition.
   - **Behavioral ablation exposes Marketing R2 collapse:** Adding 12 behavioral features boosts real Marketing AUC by `+0.104` (`0.691 → 0.795`), preserved by `Gaussian Copula (+0.157)` and `Deep TVAE (+0.117)`, whereas all three LLMs lose Marketing behavioral lift under R2 few-shot persona prompting (`GPT-6 +0.018`, `Nemotron −0.006`, `Qwen3.8-Max −0.219`, whose linear decision boundary inverts from `+0.44` to `−0.15` cosine similarity).
   - **Temperature sensitivity (`Nemotron 3 Ultra 550B`, `T = 0.2` vs. `T = 0.7`, `N = 300`):** Lowering temperature to `0.2` degrades marginal fidelity, correlation error, base-rate calibration, and Brier score across both domains (Airline Brier `0.234 → 0.422`, Marketing AUC `0.698 → 0.646`).
   - **Memorization check:** `Stratified` copies `2.37%` exact Marketing training rows (`DCR P01 = 0.00`); all LLMs, Copula, Bayesian Networks, and Deep TVAE record `0.0%` exact training matches.

2. **Part B (Individual Outcome Prediction — `N = 10` Pilot & `N = 40` Behavioral Ablation, 0 Web Sources):**
   - With **6 demographics only (`N = 40` Marketing)**, neither LLMs nor supervised models beat the constant base rate (`Brier 0.1102`).
   - Adding the **12 behavioral columns** on the exact same 40 customers yields statistically significant paired bootstrap gains for every model (2,000 paired resamples, all 95% CIs exclude zero): **`GPT-6.2` (zero-shot, 0 training rows)** improves Brier `0.1151 → 0.0797` (`ΔBrier = −0.0354`, 95% CI `[−0.0683, −0.0082]`, `p = 0.002`, `AUC 0.651 → 0.869`), beating supervised `Real LR` (`0.0977`) and tying `Real RF` (`0.0793`); **`Qwen3.8-Max`** improves `0.1596 → 0.1004` (`ΔBrier = −0.0592`, `p < 0.001`).
   - On **`N = 40` Airline**, zero-shot `GPT-6.2` reaches `Brier 0.0937` (`AUC 0.959`, Skill `+61.7%`), closely tracking `Real LR` (`0.0851`).

---

## Repository Structure

```text
Project/
├── configs/
│   └── schemas.json                       # Declared schema bounds for marketing & airline
├── data/
│   ├── real/{airline,marketing}/          # Raw, cleaned, and zero-overlap train/test splits
│   └── synthetic/part_a/                  # classical/ (all 5), gpt/, qwenmax/, nemotron/ (+ temp_ablation/)
├── experiments/
│   ├── part_a_logs/                       # Raw prompts, responses, manifests, audit CSVs
│   ├── part_b_pilot/                      # N = 10 multi-model exploratory pilot
│   └── part_b_n40/                        # N = 40 stratified behavioral ablation + manual_provenance.json
├── src/
│   ├── core/
│   │   ├── benchmark_domains.py           # Shared dataset loader & domain invariant checks
│   │   ├── research_controls.py           # Grouped splitting, schema validation, strict CSV parser
│   │   ├── evaluation_metrics.py          # Unified Part A fidelity, dispersion, DCR & TSTR metrics
│   │   └── llm_router.py                  # LangChain (langchain-openai) multi-provider failover router
│   ├── experiments/
│   │   ├── nemotron_temp_ablation.py      # Controlled Nemotron 3 Ultra temperature ablation runner
│   │   └── part_b_n40.py                  # Part B N = 40 stratified benchmark generator & fast scorer
│   └── analysis/
│       ├── evaluate_part_a.py             # Official Part A matched-N evaluator (44 benchmark rows)
│       ├── deep_part_a.py                 # 5-seed + 1,000-bootstrap CIs, RF/HGB, Behavioral Ablation, Qwen autopsy
│       ├── analyze_part_b.py              # Part B N = 10 pilot audit & ChatGPT reply stability
│       └── build_figures.py               # Editorial IEEE figure generator (dual vector PDF + 300-DPI PNG)
├── tests/
│   └── test_research_controls.py          # 10 unit tests verifying zero overlap, schema rules, parser & inputs
├── paper/
│   ├── main.tex                           # Directly editable IEEEtran LaTeX manuscript
│   ├── references.bib                     # Strict 11-reference IEEE BibTeX bibliography ([1]–[11])
│   ├── figures/fig1..fig5.pdf             # Vector PDF figures synced automatically by build_figures.py
│   └── overleaf_upload.zip                # 1-click upload bundle for Overleaf
├── presentation/
│   └── index.html                         # Standalone animated HTML5 presentation deck (13 slides)
├── docs/
│   └── ResearchPapers/                    # 13 verified peer-reviewed / arXiv PDFs + LITERATURE_MATRIX.md
└── report/
    ├── tables/                            # 14 canonical benchmark, forensic, audit & Part B CSVs
    ├── figures/                           # fig1–fig5.{png,pdf} (300-DPI raster + vector PDF)
    ├── Study_Guide.pdf                    # Complete team study & Viva preparation guide
    └── Final_Research_Paper.pdf           # Archived compiled IEEE two-column paper PDF
```

---

## Offline Reproduction Commands

Install dependencies (`Python 3.11+`):
```powershell
pip install -r requirements.txt
```

Run the full offline verification, analysis, and figure pipeline:
```powershell
# 1. Verify zero-overlap splits, schema controls, CSV parser, and Part A inputs (10/10 tests)
python -m unittest discover -s tests -v

# 2. Reproduce Part A matched-N benchmark (44 rows -> report/tables/part_a_benchmark.csv)
python -m src.analysis.evaluate_part_a

# 3. Reproduce deep Part A forensics (bootstrap CIs, RF/HGB, Behavioral Ablation, Qwen autopsy, |VR-1|)
python -m src.analysis.deep_part_a

# 4. Reproduce Part B N = 10 pilot audit and N = 40 stratified scoring (+ paired bootstrap lift)
python -m src.analysis.analyze_part_b
python -m src.experiments.part_b_n40 --score-only

# 5. Regenerate all 5 editorial IEEE figures (report/figures/*.{png,pdf} + paper/figures/*.pdf)
python -m src.analysis.build_figures --figs 1 2 3 4 5
```
