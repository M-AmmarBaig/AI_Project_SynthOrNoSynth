"""Step 4B — Stratified N = 40 Part B Benchmark Generator, Automated API Runner & Scorer.

Constructs a clean, base-rate-stratified N = 40 held-out test set per domain from
data/real/{marketing,airline}/ (strictly zero overlap with train), creating 3 tasks:
  1. marketing_demo_only       : 40 Marketing profiles with ONLY 6 demographics
  2. marketing_full_behavioral : EXACT SAME 40 Marketing profiles with all 18 demographic + behavioral columns
  3. airline_full              : 40 Airline profiles with all 16 passenger/service/delay columns

Saves prompts & answer key under experiments/part_b_n40/.
Automatically runs:
  - In-domain classical baselines (Constant Base Rate, Real LogisticRegression, Real RandomForest)
  - NVIDIA Nemotron 3 Ultra 550B via src.llm_router (resumable; skips if already saved)
  - Any drop-in manual model responses (e.g., gpt_*.csv, qwenmax_*.csv) placed in experiments/part_b_n40/responses/

Outputs under report/tables/:
  - part_b_n40_scores.csv      : Brier (with 1,000-bootstrap 95% CI), Brier Skill, ROC-AUC (with 95% CI),
                                 LogLoss, MAE, Calibration Bias
  - part_b_n40_per_profile.csv : Per-profile probabilities & squared errors
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.benchmark_domains import get_domains

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "real"
PART_B_DIR = ROOT / "experiments" / "part_b_n40"
PROMPTS_DIR = PART_B_DIR / "prompts"
RESP_DIR = PART_B_DIR / "responses"
OUT_DIR = ROOT / "report" / "tables"

N_PROFILES = 40
SEED = 2026
N_BOOT = 1000
LLM_TEMP = 0.2  # Low temperature for stable probability calibration; logged explicitly in manifest


TASKS = {
    "marketing_demo_only": {
        "domain": "marketing",
        "prefix": "M",
        "instruction": (
            "Estimate the probability that each customer accepted the last marketing campaign offer "
            "(Response=1) using only the demographic attributes provided.\n"
            "Return exactly 40 predictions as CSV with the header profile_id,probability. "
            "Give a probability between 0 and 1 for each profile. Preserve each profile ID. "
            "Return only the CSV, without explanations or Markdown fences."
        ),
        "cat": ["Education", "Marital_Status"],
        "num": ["Age", "Income", "Kidhome", "Teenhome"],
    },
    "marketing_full_behavioral": {
        "domain": "marketing",
        "prefix": "M",
        "instruction": (
            "Estimate the probability that each customer accepted the last marketing campaign offer "
            "(Response=1) using the household demographics, 2-year spending history across 6 product "
            "categories, shopping channel counts, and recency provided.\n"
            "Return exactly 40 predictions as CSV with the header profile_id,probability. "
            "Give a probability between 0 and 1 for each profile. Preserve each profile ID. "
            "Return only the CSV, without explanations or Markdown fences."
        ),
        "cat": ["Education", "Marital_Status"],
        "num": [
            "Age", "Income", "Kidhome", "Teenhome", "Recency",
            "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
            "MntSweetProducts", "MntGoldProds",
            "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases",
            "NumStorePurchases", "NumWebVisitsMonth",
        ],
    },
    "airline_full": {
        "domain": "airline",
        "prefix": "A",
        "instruction": (
            "Estimate the probability that each passenger reported being satisfied after the flight "
            "(Satisfied=1) using the passenger demographics, trip class, service ratings (0-5), and "
            "flight delays provided.\n"
            "Return exactly 40 predictions as CSV with the header profile_id,probability. "
            "Give a probability between 0 and 1 for each profile. Preserve each profile ID. "
            "Return only the CSV, without explanations or Markdown fences."
        ),
        "cat": ["Gender", "Customer Type", "Type of Travel", "Class"],
        "num": [
            "Age", "Flight Distance", "Inflight wifi service", "Ease of Online booking",
            "Food and drink", "Online boarding", "Seat comfort", "Inflight entertainment",
            "On-board service", "Cleanliness", "Departure Delay in Minutes",
            "Arrival Delay in Minutes",
        ],
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_n40_dataset() -> None:
    """Create deterministic base-rate-stratified N = 40 prompts and answer_key.csv."""
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    RESP_DIR.mkdir(parents=True, exist_ok=True)
    domains = get_domains(REAL_DIR)

    answer_rows: list[dict[str, Any]] = []
    sampled_profiles: dict[str, pd.DataFrame] = {}

    for domain, prefix in (("marketing", "M"), ("airline", "A")):
        cfg = domains[domain]
        cols = cfg["cat"] + cfg["num"]
        target = cfg["target"]
        tr = cfg["train"][cols].copy()
        te = cfg["test"][cols].copy()

        # Verify strict zero overlap with train
        tr_h = pd.util.hash_pandas_object(tr, index=False)
        te_h = pd.util.hash_pandas_object(te, index=False)
        te = te.loc[~te_h.isin(tr_h)].copy().reset_index(drop=True)

        splitter = StratifiedShuffleSplit(n_splits=1, test_size=N_PROFILES, random_state=SEED)
        _, idx = next(splitter.split(te, te[target]))
        sample_df = te.iloc[sorted(idx)].copy().reset_index(drop=True)
        sample_df.insert(0, "profile_id", [f"{prefix}{i+1:02d}" for i in range(N_PROFILES)])
        sampled_profiles[domain] = sample_df
        sample_df.to_csv(PART_B_DIR / f"profiles_{domain}.csv", index=False)

        base_rate = float(tr[target].mean())
        for _, row in sample_df.iterrows():
            answer_rows.append({
                "domain": domain,
                "profile_id": row["profile_id"],
                "outcome": int(row[target]),
                "training_base_rate": base_rate,
            })

    pd.DataFrame(answer_rows).to_csv(PART_B_DIR / "answer_key.csv", index=False)

    for task_name, tcfg in TASKS.items():
        dom = tcfg["domain"]
        df = sampled_profiles[dom]
        feat_cols = ["profile_id"] + tcfg["cat"] + tcfg["num"]
        csv_block = df[feat_cols].to_csv(index=False).strip()
        prompt_text = f"{tcfg['instruction']}\n\n{csv_block}\n"
        (PROMPTS_DIR / f"{task_name}.txt").write_text(prompt_text, encoding="utf-8")

    print(f"Generated N={N_PROFILES} stratified prompts & answer key under: {PART_B_DIR}")
    for dom in ("marketing", "airline"):
        df = sampled_profiles[dom]
        tgt = domains[dom]["target"]
        print(
            f"  {dom:9s}: N={len(df)} | positives={int(df[tgt].sum())} "
            f"({df[tgt].mean()*100:.1f}% vs train {domains[dom]['train'][tgt].mean()*100:.2f}%)"
        )


def parse_prob_csv(raw_text: str, expected_ids: list[str]) -> pd.DataFrame:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"^```(?:csv)?\s*|\s*```$", "", cleaned.strip())
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    # Find header line
    start = 0
    for i, ln in enumerate(lines):
        if "profile_id" in ln.lower() and "probability" in ln.lower():
            start = i
            break
    reader = csv.reader(io.StringIO("\n".join(lines[start:])))
    header = [h.strip().lower() for h in next(reader, [])]
    if header != ["profile_id", "probability"]:
        raise ValueError(f"Expected header profile_id,probability, got {header}")
    rows = []
    seen = set()
    for vals in reader:
        if len(vals) != 2:
            continue
        pid = vals[0].strip()
        if pid in expected_ids and pid not in seen:
            prob = float(vals[1].strip())
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"Probability out of [0,1] for {pid}: {prob}")
            rows.append({"profile_id": pid, "probability": prob})
            seen.add(pid)
    df = pd.DataFrame(rows)
    if len(df) != len(expected_ids):
        missing = [pid for pid in expected_ids if pid not in seen]
        raise ValueError(f"Expected {len(expected_ids)} valid IDs, got {len(df)}. Missing: {missing[:5]}")
    return df.set_index("profile_id").loc[expected_ids].reset_index()


def run_nemotron_api() -> None:
    """Query exact NVIDIA Nemotron 3 Ultra 550B via src.core.llm_router on the 3 N=40 prompts."""
    from src.core.llm_router import MultiProviderLLMRouter

    ans = pd.read_csv(PART_B_DIR / "answer_key.csv")
    router = MultiProviderLLMRouter(
        "nemotron-3-ultra-550b",
        cooldown_seconds=15,
        request_timeout=150,
        verify_on_init=True,
    )

    for task_name, tcfg in TASKS.items():
        out_csv = RESP_DIR / f"nemotron_{task_name}.csv"
        manifest_path = RESP_DIR / f"nemotron_{task_name}_manifest.json"
        if out_csv.exists() and manifest_path.exists():
            print(f"[SKIP] nemotron_{task_name}.csv already exists.")
            continue

        prompt_text = (PROMPTS_DIR / f"{task_name}.txt").read_text(encoding="utf-8")
        expected_ids = ans[ans["domain"] == tcfg["domain"]]["profile_id"].tolist()

        print(f"[RUN ] Part B N=40 | nemotron | {task_name} ...", flush=True)
        try:
            resp = router.invoke(
                prompt_text,
                temperature=LLM_TEMP,
                top_p=1.0,
                max_tokens=1536,
                max_rounds=2,
            )
            (RESP_DIR / f"nemotron_{task_name}_raw.txt").write_text(resp.text, encoding="utf-8")
            parsed = parse_prob_csv(resp.text, expected_ids)
            parsed.to_csv(out_csv, index=False)
            manifest = {
                "task": task_name,
                "domain": tcfg["domain"],
                "n_profiles": len(expected_ids),
                "canonical_model": resp.canonical_model,
                "model_identity": resp.provider_model_id,
                "provider": resp.provider,
                "temperature": resp.temperature,
                "top_p": resp.top_p,
                "max_tokens": resp.max_tokens,
                "effort": "reasoning_disabled_requested",
                "tools": "none",
                "prompt_hash": sha256_text(prompt_text),
                "response_hash": sha256_text(resp.text),
                "latency_ms": resp.latency_ms,
                "fallback_triggered": resp.fallback_triggered,
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[PASS] Saved {out_csv.name} ({resp.latency_ms}ms via {resp.provider})", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not complete nemotron {task_name}: {type(exc).__name__}: {str(exc)[:180]}", flush=True)
            break


def _fast_roc_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC matching sklearn.metrics.roc_auc_score (average-rank ties)."""
    n1 = int(y_true.sum())
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(probs)
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bootstrap_brier_auc(y_true: np.ndarray, probs: np.ndarray, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    briers = np.empty(N_BOOT, dtype=float)
    aucs: list[float] = []
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = probs[idx]
        diff = yp - yt
        briers[i] = float(np.mean(diff * diff))
        a = _fast_roc_auc(yt, yp)
        if np.isfinite(a):
            aucs.append(a)
    return {
        "Brier_CI_Lo": round(float(np.quantile(briers, 0.025)), 4),
        "Brier_CI_Hi": round(float(np.quantile(briers, 0.975)), 4),
        "AUC_CI_Lo": round(float(np.quantile(aucs, 0.025)), 4) if aucs else np.nan,
        "AUC_CI_Hi": round(float(np.quantile(aucs, 0.975)), 4) if aucs else np.nan,
    }


def score_all_n40() -> None:
    """Score classical baselines + all available LLM responses in experiments/part_b_n40/responses/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    domains = get_domains(REAL_DIR)
    ans = pd.read_csv(PART_B_DIR / "answer_key.csv")

    score_rows: list[dict[str, Any]] = []
    prof_rows: list[dict[str, Any]] = []

    for task_name, tcfg in TASKS.items():
        dom = tcfg["domain"]
        cfg = domains[dom]
        target = cfg["target"]
        tr = cfg["train"]
        prof_df = pd.read_csv(PART_B_DIR / f"profiles_{dom}.csv")
        sub_ans = ans[ans["domain"] == dom].reset_index(drop=True)
        y_true = sub_ans["outcome"].values.astype(int)
        base_rate = float(sub_ans["training_base_rate"].iloc[0])

        # Fit real in-domain LR and RF on the exact task columns
        prep = ColumnTransformer([
            ("num", StandardScaler(), tcfg["num"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), tcfg["cat"]),
        ])
        X_tr = prep.fit_transform(tr[tcfg["cat"] + tcfg["num"]])
        y_tr = tr[target].values
        X_te = prep.transform(prof_df[tcfg["cat"] + tcfg["num"]])

        lr_p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        rf_p = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1
        ).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        base_p = np.full(len(y_true), base_rate)
        base_brier = float(brier_score_loss(y_true, base_p))

        eval_map: list[tuple[str, str, np.ndarray]] = [
            ("baseline_const", "Baseline", base_p),
            ("real_lr", "In-Domain Ceiling", lr_p),
            ("real_rf", "In-Domain Ceiling", rf_p),
        ]

        # Discover any saved LLM responses matching *_{task_name}.csv
        for resp_path in sorted(RESP_DIR.glob(f"*_{task_name}.csv")):
            model_name = resp_path.name[: -(len(task_name) + 5)]
            df_r = pd.read_csv(resp_path)
            merged = sub_ans[["profile_id"]].merge(df_r, on="profile_id", how="left")
            if merged["probability"].notna().all():
                eval_map.append((model_name, "LLM", merged["probability"].values.astype(float)))

        for mname, mtype, probs in eval_map:
            brier = float(brier_score_loss(y_true, probs))
            auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else np.nan
            p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
            ll = float(log_loss(y_true, p_clip, labels=[0, 1]))
            mae = float(np.mean(np.abs(y_true - probs)))
            mean_p = float(np.mean(probs))
            true_rate = float(np.mean(y_true))
            skill = float(1.0 - brier / base_brier) if base_brier > 0 else np.nan
            ci = bootstrap_brier_auc(y_true, probs)

            score_rows.append({
                "Task": task_name,
                "Domain": dom,
                "Model": mname,
                "Type": mtype,
                "N": len(y_true),
                "Positives": int(y_true.sum()),
                "Brier_Score": round(brier, 4),
                "Brier_CI_Lo": ci["Brier_CI_Lo"],
                "Brier_CI_Hi": ci["Brier_CI_Hi"],
                "Brier_Skill_vs_Base": round(skill, 4),
                "ROC_AUC": round(auc, 4) if np.isfinite(auc) else np.nan,
                "AUC_CI_Lo": ci["AUC_CI_Lo"],
                "AUC_CI_Hi": ci["AUC_CI_Hi"],
                "Log_Loss": round(ll, 4),
                "MAE": round(mae, 4),
                "Mean_Pred_Prob": round(mean_p, 4),
                "True_Pos_Rate": round(true_rate, 4),
                "Calibration_Bias": round(mean_p - true_rate, 4),
            })

            for i, pid in enumerate(sub_ans["profile_id"]):
                prof_rows.append({
                    "Task": task_name,
                    "Domain": dom,
                    "Profile_ID": pid,
                    "Outcome": int(y_true[i]),
                    "Model": mname,
                    "Pred_Prob": round(float(probs[i]), 4),
                    "Sq_Error": round(float((probs[i] - y_true[i]) ** 2), 6),
                })

    df_sc = pd.DataFrame(score_rows)
    df_pr = pd.DataFrame(prof_rows)
    df_sc.to_csv(OUT_DIR / "part_b_n40_scores.csv", index=False)
    df_pr.to_csv(OUT_DIR / "part_b_n40_per_profile.csv", index=False)

    # Paired bootstrap (2,000 resamples) for Marketing Behavioral Lift (Full - Demo-Only)
    demo_pp = df_pr[df_pr["Task"] == "marketing_demo_only"]
    full_pp = df_pr[df_pr["Task"] == "marketing_full_behavioral"]
    shared_models = [m for m in ("real_lr", "real_rf", "gpt", "qwenmax", "nemotron")
                     if (m in set(demo_pp["Model"])) and (m in set(full_pp["Model"]))]
    rng_pair = np.random.default_rng(42)
    lift_rows = []
    for m in shared_models:
        d = demo_pp[demo_pp["Model"] == m].sort_values("Profile_ID").reset_index(drop=True)
        f = full_pp[full_pp["Model"] == m].sort_values("Profile_ID").reset_index(drop=True)
        y = d["Outcome"].values
        pd_p, pf_p = d["Pred_Prob"].values, f["Pred_Prob"].values
        b_demo = float(brier_score_loss(y, pd_p))
        b_full = float(brier_score_loss(y, pf_p))
        a_demo = float(roc_auc_score(y, pd_p))
        a_full = float(roc_auc_score(y, pf_p))
        dbs, das = [], []
        n = len(y)
        for _ in range(2000):
            idx = rng_pair.integers(0, n, size=n)
            yt = y[idx]
            dbs.append(float(np.mean((pf_p[idx] - yt) ** 2) - np.mean((pd_p[idx] - yt) ** 2)))
            a_f = _fast_roc_auc(yt, pf_p[idx])
            a_d = _fast_roc_auc(yt, pd_p[idx])
            if np.isfinite(a_f) and np.isfinite(a_d):
                das.append(a_f - a_d)
        lift_rows.append({
            "Model": m,
            "Brier_Demo": round(b_demo, 4),
            "Brier_Full": round(b_full, 4),
            "Delta_Brier": round(b_full - b_demo, 4),
            "Delta_Brier_CI_Lo": round(float(np.quantile(dbs, 0.025)), 4),
            "Delta_Brier_CI_Hi": round(float(np.quantile(dbs, 0.975)), 4),
            "p_Brier_improve": round(float(np.mean(np.array(dbs) >= 0.0)), 4),
            "AUC_Demo": round(a_demo, 4),
            "AUC_Full": round(a_full, 4),
            "Delta_AUC": round(a_full - a_demo, 4),
            "Delta_AUC_CI_Lo": round(float(np.quantile(das, 0.025)), 4),
            "Delta_AUC_CI_Hi": round(float(np.quantile(das, 0.975)), 4),
            "p_AUC_improve": round(float(np.mean(np.array(das) <= 0.0)), 4),
        })
    if lift_rows:
        pd.DataFrame(lift_rows).to_csv(OUT_DIR / "part_b_n40_behavioral_lift.csv", index=False)

    print("\n=== PART B STRATIFIED N = 40 BENCHMARK SCORES ===")
    show = ["Task", "Model", "Type", "Brier_Score", "Brier_CI_Lo", "Brier_CI_Hi", "Brier_Skill_vs_Base", "ROC_AUC", "Mean_Pred_Prob", "Calibration_Bias"]
    print(df_sc[show].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true", help="Skip API calls and score all saved N=40 responses.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate stratified N=40 prompts & answer key.")
    args = parser.parse_args()

    if args.regenerate or not (PART_B_DIR / "answer_key.csv").exists():
        generate_n40_dataset()
    if not args.score_only:
        run_nemotron_api()
    score_all_n40()
