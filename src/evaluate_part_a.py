from pathlib import Path
import numpy as np
import pandas as pd

from src.benchmark_domains import get_domains
from src.evaluation_metrics import evaluate_full
from src.research_controls import validate_schema

BASE = Path("outputs/known_data_v2")
OUT = Path("outputs/revised_part_a")
OUT.mkdir(parents=True, exist_ok=True)

domains = get_domains(BASE / "data/processed")

methods = [
    "naive_independent",
    "stratified",
    "gaussian_copula",
    "bayesian_network",
    "deep_tvae",
    "gpt_r1_zeroshot",
    "gpt_r2_fewshot",
    "nemotron_r1_zeroshot",
    "nemotron_r2_fewshot",
    "qwenmax_r1_zeroshot",
    "qwenmax_r2_fewshot",

]

results = []
audits = []
rejected = []

for domain, cfg in domains.items():

    cols = cfg["cat"] + cfg["num"]
    train = cfg["train"][cols].copy()
    test = cfg["test"][cols].copy()

    train_hash = pd.util.hash_pandas_object(train, index=False)
    test_hash = pd.util.hash_pandas_object(test, index=False)

    test = test.loc[~test_hash.isin(train_hash)].copy()

    candidates = {}

    for method in methods:

        if method.startswith(("gpt_", "nemotron_", "qwenmax_")):
            model, regime = method.split("_", 1)
            path = OUT / model / f"{domain}_{regime}.csv"
        elif method == "stratified":
            path = OUT / "classical" / f"{domain}_{method}_n300.csv"
        else:
            path = BASE / "data/synthetic_stage1" / f"{domain}_{method}_n300.csv"

        raw = pd.read_csv(path)[cols]
        valid, reasons = validate_schema(raw, domain)
        clean = raw.loc[valid].copy()

        bad = raw.loc[~valid].copy()
        if len(bad):
            bad["domain"] = domain
            bad["method"] = method
            bad["reason"] = reasons.loc[~valid].apply(
                lambda r: ",".join(r.index[r]), axis=1
            )
            rejected.append(bad)

        candidates[method] = {
            "schema_only": clean,
            "rule_filtered": clean.loc[~cfg["inv"](clean)]
        }

        audits.append({
            "Domain": domain,
            "Method": method,
            "Raw N": len(raw),
            "Valid N": len(clean),
            "Valid Yield %": 100 * len(clean) / len(raw),
            "Rule Filtered N": len(candidates[method]["rule_filtered"])
        })

    for arm in ["schema_only", "rule_filtered"]:

        n = min(
            len(train),
            *(len(candidates[m][arm]) for m in methods)
        )

        print(f"\n{domain} | {arm} | Matched N = {n}")

        if n < 50:
            print("[CHECK] Insufficient matched sample size")
            continue

        real_sample = train.sample(n=n, random_state=42)

        reference = evaluate_full(
            train, test, real_sample,
            cfg["cat"], cfg["num"],
            cfg["target"], cfg["inv"], 1.0
        )

        ceiling = reference["TSTR AUC"]

        if not np.isfinite(ceiling) or ceiling <= 0:
            ceiling = np.nan

        for method in methods:

            synthetic = candidates[method][arm].sample(
                n=n, random_state=42
            )

            metrics = evaluate_full(
                train, test, synthetic,
                cfg["cat"], cfg["num"],
                cfg["target"], cfg["inv"], ceiling
            )

            results.append({
                "Domain": domain,
                "Method": method,
                "Arm": arm,
                "Real Matched-N AUC": ceiling,
                "Test N": len(test),
                **metrics
            })

            print(
                f"[PASS] {method} | "
                f"AUC = {metrics['TSTR AUC']}"
            )

pd.DataFrame(results).to_csv(
    OUT / "part_a_benchmark.csv", index=False
)

pd.DataFrame(audits).to_csv(
    OUT / "part_a_validation_audit.csv", index=False
)

if rejected:
    pd.concat(rejected, ignore_index=True).to_csv(
        OUT / "part_a_rejected_rows.csv", index=False
    )

print(f"\nCompleted: {len(results)} evaluation rows")
print(f"Results saved in: {OUT}")

