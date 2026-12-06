# SynthOrNoSynth — Marketing and Airline

This is the primary workspace for Part A, Part B, and the final report.

## Research scope

The two active datasets are Retail Marketing and Airline Passenger Satisfaction.
The model families are ChatGPT, Qwen 3.8 Max, and NVIDIA Nemotron 3 Ultra.
Record the actual model label and settings for each experiment.

## Where to find everything

| Location | Contents |
|---|---|
| datasets/marketing/ | Raw marketing data, cleaned data, and benchmark train/test splits |
| datasets/airline/ | Raw airline data, cleaned data, and benchmark train/test splits |
| configs/schemas.json | Validation rules for the two active datasets |
| src/ | Shared evaluation code and the Part A benchmark entry point |
| outputs/known_data_v2/data/ | Corrected inputs used directly by the benchmark |
| outputs/revised_part_a/ | Consolidated synthetic inputs, benchmark scores, and validation audit |
| experiment_records/part_a/ | Available original prompts, model responses, manifests, batches, and audit records for the two datasets |
| outputs/part_b_pilot/prompts/ | Marketing and airline prompts used across models |
| outputs/part_b_pilot/responses/ | Collected model predictions and available provenance notes |
| outputs/part_b_pilot/answer_key.csv | Local outcomes and training base rates for scoring |
| report/ | Final write-up, figures, and tables |
| docs/history/ | Original project plan and handover, including historical scope |

## Part A — Synthetic populations

Compare five classical generators and three LLMs on the two datasets.
Each LLM has a zero-shot and a few-shot condition. The first evaluation
produced 44 score rows: 2 datasets x 2 filtering conditions x 11 methods.
Run the evaluator from this folder with the project dependencies installed:

    python -m src.evaluate_part_a

The main result is outputs/revised_part_a/part_a_benchmark.csv.
The evaluator reads the corrected splits under outputs/known_data_v2/data/.
The datasets/ folders provide convenient copies. Preserve the exact split
files used for the reported run.

To finish Part A:
- Reconcile raw model responses, retries, rejected rows, and retained rows.
- Summarize predictive utility, distribution fidelity, correlations, and diversity.
- Document the single generation round unless independent repeats are completed.

## Part B — Individual outcome prediction

Marketing predicts whether a customer accepted the last campaign offer.
Airline predicts reported satisfaction after the flight using passenger,
flight, and service information. This revised study does not test demand for
unseen products.

The pilot uses 10 profiles per dataset, sampled from the existing Part A
holdouts. Send the same saved domain prompt to each eligible model and keep
the answer key local. Record the displayed model identity, settings, and any
tool-use or endpoint limitations.

To finish the pilot:
- Collect one primary reply per model and dataset.
- Keep additional GPT replies separate from the primary predictions.
- Check that each primary reply contains the expected 10 unique IDs and
  probabilities from 0 to 1.
- Score the primary predictions against the local answer key using mean
  squared probability error (Brier score, lower is better).
- Compare each score with the training-base-rate predictor.
- Report the small sample size and the reuse of existing holdouts.
- If expanding the study, freeze the prompts and evaluation plan first.

## Final deliverables

Keep the Part A and Part B results separate in the final report. Include
methods, primary results, model provenance, limitations, and reproduction
commands. The original research plan remains available under docs/history/.
