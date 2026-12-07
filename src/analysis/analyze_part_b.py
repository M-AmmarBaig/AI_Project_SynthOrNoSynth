"""Step 4A — Complete Audit of the Existing Part B Exploratory Pilot (N = 10).

Audits all collected Part B pilot responses under experiments/part_b_pilot/ against
answer_key.csv and in-domain supervised ceilings (LogisticRegression, RandomForest)
fit on data/real/{domain}/{domain}_train.csv.

Outputs under report/tables/:
  - part_b_pilot_audit.csv         : Brier, Brier Skill, ROC-AUC, LogLoss, MAE, Calibration Bias
  - part_b_pilot_per_profile.csv   : Per-profile predictions and squared errors (M01-M10, A01-A10)
  - part_b_pilot_gpt_stability.csv : ChatGPT primary vs. second-reply stability diagnostics
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.benchmark_domains import get_domains

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "real"
PILOT_DIR = ROOT / "experiments" / "part_b_pilot"
OUT_DIR = ROOT / "report" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_prompt_table(prompt_path: Path) -> pd.DataFrame:
    lines = prompt_path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("profile_id,"))
    return pd.read_csv(io.StringIO("\n".join(lines[start:])))


def fit_in_domain_baselines() -> dict[str, dict[str, np.ndarray]]:
    """Train real supervised LR and RF models on the exact columns shown in each pilot prompt."""
    domains = get_domains(REAL_DIR)
    preds: dict[str, dict[str, np.ndarray]] = {}

    # 1. Marketing (prompt shows Year_Birth, Education, Marital_Status, Income, Kidhome, Teenhome)
    mkt_prompt = parse_prompt_table(PILOT_DIR / "prompts" / "marketing.txt")
    # Convert Year_Birth -> Age using exact dataset reference (check offset against clean/train)
    mkt_tr = domains["marketing"]["train"].copy()
    mkt_raw = pd.read_csv(REAL_DIR / "marketing" / "marketing_campaign.csv", sep="\t")
    # marketing_clean computes Age = 2014 - Year_Birth (verify from exact match)
    mkt_clean = pd.read_csv(REAL_DIR / "marketing" / "marketing_clean.csv")
    ref_year = int(round((mkt_clean["Age"] + mkt_raw.loc[mkt_raw["ID"].isin(mkt_clean["ID"]), "Year_Birth"].values[:len(mkt_clean)]).median())) if "ID" in mkt_clean.columns and "ID" in mkt_raw.columns else 2014
    # Safer: inspect marketing_test directly to map Age = ref_year - Year_Birth
    mkt_te = domains["marketing"]["test"].copy()
    # Find ref_year by matching Income + Kidhome + Teenhome + Education + Marital_Status
    ages = []
    for _, row in mkt_prompt.iterrows():
        m = mkt_te[
            (mkt_te["Education"] == row["Education"])
            & (mkt_te["Marital_Status"] == row["Marital_Status"])
            & (np.isclose(mkt_te["Income"], row["Income"], atol=1.0))
            & (mkt_te["Kidhome"] == row["Kidhome"])
            & (mkt_te["Teenhome"] == row["Teenhome"])
        ]
        if len(m) >= 1:
            ages.append(int(m.iloc[0]["Age"] + row["Year_Birth"]))
    ref_year = int(round(np.median(ages))) if ages else 2014
    mkt_prompt["Age"] = ref_year - mkt_prompt["Year_Birth"]

    cat_m = ["Education", "Marital_Status"]
    num_m = ["Age", "Income", "Kidhome", "Teenhome"]
    prep_m = ColumnTransformer([
        ("num", StandardScaler(), num_m),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_m),
    ])
    X_tr_m = prep_m.fit_transform(mkt_tr[cat_m + num_m])
    y_tr_m = mkt_tr["Response"].values
    X_te_m = prep_m.transform(mkt_prompt[cat_m + num_m])

    lr_m = LogisticRegression(max_iter=1000).fit(X_tr_m, y_tr_m)
    rf_m = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1).fit(X_tr_m, y_tr_m)
    preds["marketing"] = {
        "real_lr_prompt_cols": lr_m.predict_proba(X_te_m)[:, 1],
        "real_rf_prompt_cols": rf_m.predict_proba(X_te_m)[:, 1],
    }

    # 2. Airline (prompt shows all columns except Gender)
    air_prompt = parse_prompt_table(PILOT_DIR / "prompts" / "airline.txt")
    air_tr = domains["airline"]["train"].copy()
    cat_a = ["Customer Type", "Type of Travel", "Class"]
    num_a = [c for c in air_prompt.columns if c not in ["profile_id"] + cat_a]
    prep_a = ColumnTransformer([
        ("num", StandardScaler(), num_a),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_a),
    ])
    X_tr_a = prep_a.fit_transform(air_tr[cat_a + num_a])
    y_tr_a = air_tr["Satisfied"].values
    X_te_a = prep_a.transform(air_prompt[cat_a + num_a])

    lr_a = LogisticRegression(max_iter=1000).fit(X_tr_a, y_tr_a)
    rf_a = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1).fit(X_tr_a, y_tr_a)
    preds["airline"] = {
        "real_lr_prompt_cols": lr_a.predict_proba(X_te_a)[:, 1],
        "real_rf_prompt_cols": rf_a.predict_proba(X_te_a)[:, 1],
    }
    return preds


def score_vector(y_true: np.ndarray, probs: np.ndarray, base_brier: float) -> dict[str, float]:
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y_true, probs))
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else np.nan
    ll = float(log_loss(y_true, p_clip, labels=[0, 1]))
    mae = float(np.mean(np.abs(y_true - probs)))
    mean_p = float(np.mean(probs))
    true_rate = float(np.mean(y_true))
    skill = float(1.0 - brier / base_brier) if base_brier > 0 else np.nan
    return {
        "Brier_Score": round(brier, 6),
        "Brier_Skill_vs_Base": round(skill, 4),
        "ROC_AUC": round(auc, 4) if np.isfinite(auc) else np.nan,
        "Log_Loss": round(ll, 4),
        "MAE": round(mae, 4),
        "Mean_Pred_Prob": round(mean_p, 4),
        "True_Pos_Rate": round(true_rate, 4),
        "Calibration_Bias": round(mean_p - true_rate, 4),
    }


def run_pilot_audit() -> None:
    ans = pd.read_csv(PILOT_DIR / "answer_key.csv")
    in_dom = fit_in_domain_baselines()

    audit_rows: list[dict[str, Any]] = []
    per_profile_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []

    model_files = [
        ("baseline_const", None, "Primary", "Constant training base-rate predictor"),
        ("real_lr_prompt_cols", None, "Reference", "Real train LogisticRegression on exact prompt columns"),
        ("real_rf_prompt_cols", None, "Reference", "Real train RandomForest on exact prompt columns"),
        ("gpt", "{dom}.csv", "Primary", "GPT-6 (Free Web UI, primary reply)"),
        ("gpt_second_reply", "{dom}_second_reply.csv", "Sensitivity", "GPT-6 (Free Web UI, secondary reply)"),
        ("nemotron", "{dom}.csv", "Primary", "Nemotron 3 Ultra 550B (OpenRouter API)"),
        ("qwenmax", "{dom}.csv", "Primary", "Qwen 3.8 Max (Web UI; 126 Sources ON for Marketing)"),
    ]

    for domain in ("marketing", "airline"):
        sub_ans = ans[ans["domain"] == domain].reset_index(drop=True)
        y_true = sub_ans["outcome"].values.astype(int)
        base_rate = float(sub_ans["training_base_rate"].iloc[0])
        base_probs = np.full(len(sub_ans), base_rate)
        base_brier = float(brier_score_loss(y_true, base_probs))

        preds_by_model: dict[str, np.ndarray] = {}

        for mkey, fname_tmpl, role, notes in model_files:
            if mkey == "baseline_const":
                probs = base_probs
            elif mkey in ("real_lr_prompt_cols", "real_rf_prompt_cols"):
                probs = in_dom[domain][mkey]
            else:
                prefix = "gpt" if mkey.startswith("gpt") else mkey
                fname = f"{prefix}_{fname_tmpl.format(dom=domain)}"
                df_p = pd.read_csv(PILOT_DIR / "responses" / fname)
                merged = sub_ans[["profile_id"]].merge(df_p, on="profile_id", how="left")
                assert merged["probability"].notna().all(), f"Missing IDs in {fname}"
                probs = merged["probability"].values.astype(float)

            preds_by_model[mkey] = probs
            metrics = score_vector(y_true, probs, base_brier)
            audit_rows.append({
                "Domain": domain,
                "Model": mkey,
                "Role": role,
                "N": len(y_true),
                "Positives": int(y_true.sum()),
                **metrics,
                "Notes": notes,
            })

            for i, pid in enumerate(sub_ans["profile_id"]):
                per_profile_rows.append({
                    "Domain": domain,
                    "Profile_ID": pid,
                    "Outcome": int(y_true[i]),
                    "Model": mkey,
                    "Pred_Prob": round(float(probs[i]), 4),
                    "Sq_Error": round(float((probs[i] - y_true[i]) ** 2), 6),
                })

        # ChatGPT Reply 1 vs Reply 2 stability
        p1, p2 = preds_by_model["gpt"], preds_by_model["gpt_second_reply"]
        b1 = float(brier_score_loss(y_true, p1))
        b2 = float(brier_score_loss(y_true, p2))
        r_val = float(stats.pearsonr(p1, p2).statistic)
        stability_rows.append({
            "Domain": domain,
            "Brier_Reply1": round(b1, 6),
            "Brier_Reply2": round(b2, 6),
            "Delta_Brier": round(b2 - b1, 6),
            "Pearson_r": round(r_val, 4),
            "Mean_Abs_Diff": round(float(np.mean(np.abs(p1 - p2))), 4),
            "Max_Abs_Diff": round(float(np.max(np.abs(p1 - p2))), 4),
        })

    df_aud = pd.DataFrame(audit_rows)
    df_prof = pd.DataFrame(per_profile_rows)
    df_stab = pd.DataFrame(stability_rows)

    df_aud.to_csv(OUT_DIR / "part_b_pilot_audit.csv", index=False)
    df_prof.to_csv(OUT_DIR / "part_b_pilot_per_profile.csv", index=False)
    df_stab.to_csv(OUT_DIR / "part_b_pilot_gpt_stability.csv", index=False)

    print("=== PART B EXPLORATORY PILOT AUDIT (N = 10) ===")
    cols_show = ["Domain", "Model", "Role", "Brier_Score", "Brier_Skill_vs_Base", "ROC_AUC", "Mean_Pred_Prob", "True_Pos_Rate", "Calibration_Bias"]
    print(df_aud[cols_show].to_string(index=False))
    print("\n=== CHATGPT PRIMARY VS SECOND REPLY STABILITY ===")
    print(df_stab.to_string(index=False))


if __name__ == "__main__":
    run_pilot_audit()
