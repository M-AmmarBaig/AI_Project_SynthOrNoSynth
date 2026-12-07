"""Step 3 — Deep Part A Statistical Forensics & Behavioral Ablation (100% Offline).

Produces 5 clean, paper-ready tables under report/tables/:
  1. part_a_uncertainty_and_models.csv  : 5-seed mean±SD, 1000-bootstrap 95% CIs,
                                          LR/RF/HGB TSTR, mean |var_ratio - 1|, DCR tails.
  2. part_a_behavioral_ablation.csv     : Demographics-Only vs Demographics+Behavior TSTR lift.
  3. part_a_feature_variance_ratios.csv : Per-feature sigma_syn/sigma_real and |ratio - 1|.
  4. part_a_qwen_r2_autopsy.csv         : Feature-target Spearman & LR-coef forensics for Qwen R1->R2 vs GPT R1->R2.
  5. part_a_reconciled_generation_audit.csv : Raw attrition, duplicates, violations & privacy tail audit.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.benchmark_domains import get_domains
from src.research_controls import validate_schema

ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "data" / "real"
SYN_DIR = ROOT / "data" / "synthetic" / "part_a"
LOG_DIR = ROOT / "experiments" / "part_a_logs"
OUT_DIR = ROOT / "report" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAIN_METHODS = [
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

EXTRA_METHODS = [
    "nemotron_r1_zeroshot_t02",
]

SEEDS = (42, 101, 202, 303, 404)
N_BOOT = 1000

DEMO_FEATURES = {
    "marketing": {
        "cat": ["Education", "Marital_Status"],
        "num": ["Age", "Income", "Kidhome", "Teenhome"],
    },
    "airline": {
        "cat": ["Gender", "Customer Type", "Type of Travel", "Class"],
        "num": ["Age", "Flight Distance"],
    },
}


def load_method_df(domain: str, method: str, cols: list[str]) -> pd.DataFrame:
    if method == "nemotron_r1_zeroshot_t02":
        p = SYN_DIR / "nemotron" / "temp_ablation" / f"{domain}_r1_zeroshot_t02.csv"
    elif method.startswith(("gpt_", "nemotron_", "qwenmax_")):
        model, regime = method.split("_", 1)
        p = SYN_DIR / model / f"{domain}_{regime}.csv"
    else:
        p = SYN_DIR / "classical" / f"{domain}_{method}_n300.csv"
    df = pd.read_csv(p)[cols]
    valid, _ = validate_schema(df, domain)
    return df.loc[valid].copy()


def build_preprocessor(cat_cols: list[str], num_cols: list[str], dense: bool = False) -> ColumnTransformer:
    steps: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        steps.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        steps.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), cat_cols)
        )
    return ColumnTransformer(steps)


def fit_predict_probs(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    target_col: str,
    model_kind: str = "lr",
) -> tuple[np.ndarray | None, float, float]:
    if train_df[target_col].nunique() < 2 or train_df[target_col].value_counts().min() < 2:
        return None, np.nan, np.nan

    dense = model_kind in ("rf", "hgb")
    prep = build_preprocessor(cat_cols, num_cols, dense=dense)
    X_tr = prep.fit_transform(train_df)
    X_te = prep.transform(test_df)
    y_tr = train_df[target_col].values
    y_te = test_df[target_col].values

    if model_kind == "lr":
        clf = LogisticRegression(max_iter=1000)
    elif model_kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=1
        )
    elif model_kind == "hgb":
        clf = HistGradientBoostingClassifier(
            max_depth=5, max_iter=60, learning_rate=0.08, min_samples_leaf=10, random_state=42
        )
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    return probs, float(roc_auc_score(y_te, probs)), float(brier_score_loss(y_te, probs))


def bootstrap_auc_brier(
    y_true: np.ndarray, probs: np.ndarray | None, n_boot: int = N_BOOT, seed: int = 42
) -> tuple[float, float, float, float]:
    if probs is None or np.any(~np.isfinite(probs)):
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs, briers = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        yp = probs[idx]
        aucs.append(roc_auc_score(yt, yp))
        briers.append(brier_score_loss(yt, yp))
    return (
        float(np.quantile(aucs, 0.025)),
        float(np.quantile(aucs, 0.975)),
        float(np.quantile(briers, 0.025)),
        float(np.quantile(briers, 0.975)),
    )


def compute_dcr_and_privacy(
    real_tr: pd.DataFrame, syn_df: pd.DataFrame, cat_cols: list[str], feat_num: list[str], all_cols: list[str]
) -> dict[str, float]:
    prep = build_preprocessor(cat_cols, feat_num, dense=True)
    Z_real = prep.fit_transform(real_tr)
    Z_syn = prep.transform(syn_df)
    nearest = cdist(Z_syn, Z_real, metric="euclidean").min(axis=1)
    tr_hash = pd.util.hash_pandas_object(real_tr[all_cols], index=False)
    syn_hash = pd.util.hash_pandas_object(syn_df[all_cols], index=False)
    return {
        "DCR_P01": float(np.quantile(nearest, 0.01)),
        "DCR_P05": float(np.quantile(nearest, 0.05)),
        "DCR_Med": float(np.median(nearest)),
        "Exact_Train_Match_Pct": float(syn_hash.isin(tr_hash).mean() * 100.0),
        "Within_Syn_Dup_Pct": float((1.0 - len(syn_df[all_cols].drop_duplicates()) / len(syn_df)) * 100.0),
    }


def compute_variance_stats(
    real_tr: pd.DataFrame, syn_df: pd.DataFrame, feat_num: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ratios = []
    per_feat = []
    for c in feat_num:
        s_real = float(real_tr[c].std())
        s_syn = float(syn_df[c].std())
        r = s_syn / (s_real + 1e-9)
        abs_dev = abs(r - 1.0)
        ratios.append((c, r, abs_dev, s_real, s_syn))
        per_feat.append({
            "Feature": c,
            "Real_SD": round(s_real, 4),
            "Syn_SD": round(s_syn, 4),
            "Var_Ratio": round(r, 4),
            "Abs_Dev_From_1": round(abs_dev, 4),
            "Status": "collapsed(<0.5)" if r < 0.5 else ("inflated(>1.5)" if r > 1.5 else "ok"),
        })
    r_vals = [x[1] for x in ratios]
    dev_vals = [x[2] for x in ratios]
    summary = {
        "Mean_Var_Ratio": round(float(np.mean(r_vals)), 3),
        "Mean_Abs_Var_Ratio_Dev": round(float(np.mean(dev_vals)), 3),
        "Median_Abs_Var_Ratio_Dev": round(float(np.median(dev_vals)), 3),
        "Max_Abs_Var_Ratio_Dev": round(float(np.max(dev_vals)), 3),
        "Collapsed_Feats_Lt05": int(sum(v < 0.5 for v in r_vals)),
        "Inflated_Feats_Gt15": int(sum(v > 1.5 for v in r_vals)),
        "Worst_Feature": max(ratios, key=lambda x: x[2])[0],
        "Worst_Feature_Ratio": round(float(max(ratios, key=lambda x: x[2])[1]), 3),
    }
    return summary, per_feat


def run_deep_analysis() -> None:
    domains = get_domains(REAL_DIR)

    uncertainty_rows: list[dict[str, Any]] = []
    behav_rows: list[dict[str, Any]] = []
    var_feat_rows: list[dict[str, Any]] = []
    autopsy_rows: list[dict[str, Any]] = []
    reconciled_rows: list[dict[str, Any]] = []

    for domain, cfg in domains.items():
        cols = cfg["cat"] + cfg["num"]
        target = cfg["target"]
        feat_num = [c for c in cfg["num"] if c != target]

        train = cfg["train"][cols].copy()
        test = cfg["test"][cols].copy()
        tr_hash = pd.util.hash_pandas_object(train, index=False)
        te_hash = pd.util.hash_pandas_object(test, index=False)
        test = test.loc[~te_hash.isin(tr_hash)].copy().reset_index(drop=True)
        y_te = test[target].values

        # Load all clean candidates
        all_methods = MAIN_METHODS + EXTRA_METHODS
        clean_map: dict[str, pd.DataFrame] = {
            m: load_method_df(domain, m, cols) for m in all_methods
        }

        # Exact matched N matching official Part A schema_only arm (min across MAIN_METHODS)
        matched_n = min(len(train), *(len(clean_map[m]) for m in MAIN_METHODS))
        print(f"\n=== {domain.upper()} | schema_only Matched N = {matched_n} | Test N = {len(test)} ===")

        # Real matched-N ceiling across 5 seeds + canonical seed 42
        real_eval_list = ["real_matched_n"] + all_methods

        # First compute Real Matched-N behavioral baseline so we can compute behavioral lift retention %
        real_demo_cat = DEMO_FEATURES[domain]["cat"]
        real_demo_num = DEMO_FEATURES[domain]["num"]

        real_s42 = train.sample(n=matched_n, random_state=42)
        _, real_demo_lr, _ = fit_predict_probs(real_s42, test, real_demo_cat, real_demo_num, target, "lr")
        _, real_full_lr, _ = fit_predict_probs(real_s42, test, cfg["cat"], feat_num, target, "lr")
        _, real_demo_hgb, _ = fit_predict_probs(real_s42, test, real_demo_cat, real_demo_num, target, "hgb")
        _, real_full_hgb, _ = fit_predict_probs(real_s42, test, cfg["cat"], feat_num, target, "hgb")
        real_lr_lift = real_full_lr - real_demo_lr
        real_hgb_lift = real_full_hgb - real_demo_hgb

        # Reference real LR coefs (for Qwen R2 autopsy cosine similarity)
        ref_prep = build_preprocessor(cfg["cat"], feat_num, dense=True)
        X_ref_tr = ref_prep.fit_transform(train)
        ref_lr = LogisticRegression(max_iter=1000).fit(X_ref_tr, train[target].values)
        ref_coef = ref_lr.coef_[0]

        for method in real_eval_list:
            pool_df = train if method == "real_matched_n" else clean_map[method]

            # 1. 5-seed subsampling evaluation (LR)
            lr_aucs, lr_briers = [], []
            rf_aucs, hgb_aucs = [], []
            for sd in SEEDS:
                samp = pool_df.sample(n=matched_n, random_state=sd)
                _, auc_lr, br_lr = fit_predict_probs(samp, test, cfg["cat"], feat_num, target, "lr")
                _, auc_rf, _ = fit_predict_probs(samp, test, cfg["cat"], feat_num, target, "rf")
                _, auc_hgb, _ = fit_predict_probs(samp, test, cfg["cat"], feat_num, target, "hgb")
                lr_aucs.append(auc_lr)
                lr_briers.append(br_lr)
                rf_aucs.append(auc_rf)
                hgb_aucs.append(auc_hgb)

            # 2. Canonical seed 42 bootstrap 95% CIs + non-linear models + variance + privacy
            s42 = pool_df.sample(n=matched_n, random_state=42)
            probs_lr, auc_lr_42, br_lr_42 = fit_predict_probs(s42, test, cfg["cat"], feat_num, target, "lr")
            probs_rf, auc_rf_42, br_rf_42 = fit_predict_probs(s42, test, cfg["cat"], feat_num, target, "rf")
            probs_hgb, auc_hgb_42, br_hgb_42 = fit_predict_probs(s42, test, cfg["cat"], feat_num, target, "hgb")

            auc_ci_lo, auc_ci_hi, br_ci_lo, br_ci_hi = bootstrap_auc_brier(y_te, probs_lr)
            rf_ci_lo, rf_ci_hi, _, _ = bootstrap_auc_brier(y_te, probs_rf)
            hgb_ci_lo, hgb_ci_hi, _, _ = bootstrap_auc_brier(y_te, probs_hgb)

            var_summary, per_feat_list = compute_variance_stats(train, s42, feat_num)
            for pf in per_feat_list:
                var_feat_rows.append({"Domain": domain, "Method": method, **pf})

            priv = compute_dcr_and_privacy(train, s42, cfg["cat"], feat_num, cols)
            inv_viol_pct = float(cfg["inv"](s42).mean() * 100.0)

            uncertainty_rows.append({
                "Domain": domain,
                "Method": method,
                "Matched_N": matched_n,
                "LR_AUC_s42": round(auc_lr_42, 4),
                "LR_AUC_CI_Lo": round(auc_ci_lo, 4),
                "LR_AUC_CI_Hi": round(auc_ci_hi, 4),
                "LR_AUC_5Seed_Mean": round(float(np.nanmean(lr_aucs)), 4),
                "LR_AUC_5Seed_SD": round(float(np.nanstd(lr_aucs, ddof=1)), 4),
                "LR_Brier_s42": round(br_lr_42, 4),
                "LR_Brier_CI_Lo": round(br_ci_lo, 4),
                "LR_Brier_CI_Hi": round(br_ci_hi, 4),
                "LR_Brier_5Seed_Mean": round(float(np.nanmean(lr_briers)), 4),
                "LR_Brier_5Seed_SD": round(float(np.nanstd(lr_briers, ddof=1)), 4),
                "RF_AUC_s42": round(auc_rf_42, 4),
                "RF_AUC_CI_Lo": round(rf_ci_lo, 4),
                "RF_AUC_CI_Hi": round(rf_ci_hi, 4),
                "RF_AUC_5Seed_Mean": round(float(np.nanmean(rf_aucs)), 4),
                "RF_Brier_s42": round(br_rf_42, 4),
                "HGB_AUC_s42": round(auc_hgb_42, 4),
                "HGB_AUC_CI_Lo": round(hgb_ci_lo, 4),
                "HGB_AUC_CI_Hi": round(hgb_ci_hi, 4),
                "HGB_AUC_5Seed_Mean": round(float(np.nanmean(hgb_aucs)), 4),
                "HGB_Brier_s42": round(br_hgb_42, 4),
                **var_summary,
                "Inv_Viol_Pct": round(inv_viol_pct, 2),
                "DCR_P01": round(priv["DCR_P01"], 3),
                "DCR_P05": round(priv["DCR_P05"], 3),
                "DCR_Med": round(priv["DCR_Med"], 3),
                "Exact_Train_Match_Pct": round(priv["Exact_Train_Match_Pct"], 2),
                "Within_Syn_Dup_Pct": round(priv["Within_Syn_Dup_Pct"], 2),
            })

            # 3. Behavioral Ablation: Demographics-Only vs Demographics+Behavior (reuse full 5-seed arrays!)
            demo_lr_s, demo_hgb_s = [], []
            for sd in SEEDS:
                samp = pool_df.sample(n=matched_n, random_state=sd)
                _, d_lr, _ = fit_predict_probs(samp, test, real_demo_cat, real_demo_num, target, "lr")
                _, d_hg, _ = fit_predict_probs(samp, test, real_demo_cat, real_demo_num, target, "hgb")
                demo_lr_s.append(d_lr)
                demo_hgb_s.append(d_hg)
            full_lr_s = lr_aucs
            full_hgb_s = hgb_aucs

            d_lr_42 = demo_lr_s[0]
            d_hgb_42 = demo_hgb_s[0]
            _, _, d_br_42 = fit_predict_probs(s42, test, real_demo_cat, real_demo_num, target, "lr")
            lr_lift_42 = auc_lr_42 - d_lr_42
            hgb_lift_42 = auc_hgb_42 - d_hgb_42
            behav_rows.append({
                "Domain": domain,
                "Method": method,
                "Matched_N": matched_n,
                "Demo_Only_LR_AUC_s42": round(d_lr_42, 4),
                "Full_LR_AUC_s42": round(auc_lr_42, 4),
                "LR_Behavioral_Lift_s42": round(lr_lift_42, 4),
                "LR_Lift_Retention_Pct": round(100.0 * lr_lift_42 / real_lr_lift, 1) if abs(real_lr_lift) > 1e-6 else np.nan,
                "Demo_Only_LR_5Seed_Mean": round(float(np.nanmean(demo_lr_s)), 4),
                "Full_LR_5Seed_Mean": round(float(np.nanmean(full_lr_s)), 4),
                "LR_Lift_5Seed_Mean": round(float(np.nanmean(np.array(full_lr_s) - np.array(demo_lr_s))), 4),
                "Demo_Only_LR_Brier_s42": round(d_br_42, 4),
                "Full_LR_Brier_s42": round(br_lr_42, 4),
                "Demo_Only_HGB_AUC_s42": round(d_hgb_42, 4),
                "Full_HGB_AUC_s42": round(auc_hgb_42, 4),
                "HGB_Behavioral_Lift_s42": round(hgb_lift_42, 4),
                "HGB_Lift_Retention_Pct": round(100.0 * hgb_lift_42 / real_hgb_lift, 1) if abs(real_hgb_lift) > 1e-6 else np.nan,
                "HGB_Lift_5Seed_Mean": round(float(np.nanmean(np.array(full_hgb_s) - np.array(demo_hgb_s))), 4),
            })

            print(
                f"  {method:26s} | LR={auc_lr_42:.3f} [{auc_ci_lo:.3f},{auc_ci_hi:.3f}] | "
                f"RF={auc_rf_42:.3f} | HGB={auc_hgb_42:.3f} | "
                f"Demo->Full={d_lr_42:.3f}->{auc_lr_42:.3f} ({lr_lift_42:+.3f}) | "
                f"|VR-1|={var_summary['Mean_Abs_Var_Ratio_Dev']:.3f}"
            )

        # 4. Forensic Autopsy: Qwen R1->R2 collapse vs GPT R1->R2 & Nemotron R1->R2
        real_rho = {
            c: float(stats.spearmanr(train[c], train[target]).statistic)
            for c in feat_num
        }
        # Top predictive numeric features in real train (|rho| >= 0.10)
        sig_feats = [c for c, r in real_rho.items() if abs(r) >= 0.10]

        for m in [
            "real_matched_n",
            "deep_tvae",
            "gaussian_copula",
            "bayesian_network",
            "gpt_r1_zeroshot",
            "gpt_r2_fewshot",
            "nemotron_r1_zeroshot",
            "nemotron_r2_fewshot",
            "nemotron_r1_zeroshot_t02",
            "qwenmax_r1_zeroshot",
            "qwenmax_r2_fewshot",
        ]:
            df_m = (train.sample(n=matched_n, random_state=42)) if m == "real_matched_n" else clean_map[m].sample(n=matched_n, random_state=42)
            syn_rho = {}
            for c in feat_num:
                val = stats.spearmanr(df_m[c], df_m[target]).statistic
                syn_rho[c] = 0.0 if not np.isfinite(val) else float(val)

            sign_flips = [
                c for c in sig_feats
                if (real_rho[c] * syn_rho[c] < 0) and (abs(syn_rho[c]) >= 0.05)
            ]
            mean_abs_rho_err = float(np.mean([abs(real_rho[c] - syn_rho[c]) for c in feat_num]))
            worst_rho_feat = max(feat_num, key=lambda c: abs(real_rho[c] - syn_rho[c]))

            # LR coefficient cosine similarity with real train LR
            X_m = ref_prep.transform(df_m)
            if df_m[target].nunique() == 2 and df_m[target].value_counts().min() >= 2:
                lr_m = LogisticRegression(max_iter=1000).fit(X_m, df_m[target].values)
                coef_m = lr_m.coef_[0]
                cos_sim = float(np.dot(ref_coef, coef_m) / (np.linalg.norm(ref_coef) * np.linalg.norm(coef_m) + 1e-12))
            else:
                cos_sim = np.nan

            # Feature-feature correlation worst pair
            R_r = train[cfg["num"]].corr(method="spearman").fillna(0)
            R_s = df_m[cfg["num"]].corr(method="spearman").fillna(0)
            diff_mat = (R_r - R_s).abs()
            np.fill_diagonal(diff_mat.values, 0.0)
            idx_max = np.unravel_index(np.argmax(diff_mat.values), diff_mat.shape)
            pair_a, pair_b = diff_mat.index[idx_max[0]], diff_mat.columns[idx_max[1]]
            max_pair_err = float(diff_mat.values[idx_max])

            var_s, _ = compute_variance_stats(train, df_m, feat_num)
            autopsy_rows.append({
                "Domain": domain,
                "Method": m,
                "Target_Prev_Real_Pct": round(float(train[target].mean() * 100), 2),
                "Target_Prev_Syn_Pct": round(float(df_m[target].mean() * 100), 2),
                "LR_Coef_Cosine_vs_Real": round(cos_sim, 4),
                "Mean_Abs_Target_Rho_Err": round(mean_abs_rho_err, 4),
                "Sign_Flips_Count": len(sign_flips),
                "Sign_Flip_Features": "; ".join(sign_flips) if sign_flips else "none",
                "Worst_Target_Rho_Feat": worst_rho_feat,
                "Real_Rho_Worst": round(real_rho[worst_rho_feat], 3),
                "Syn_Rho_Worst": round(syn_rho[worst_rho_feat], 3),
                "Worst_Corr_Pair": f"{pair_a} x {pair_b}",
                "Worst_Corr_Pair_Err": round(max_pair_err, 3),
                "Mean_Var_Ratio": var_s["Mean_Var_Ratio"],
                "Mean_Abs_Var_Ratio_Dev": var_s["Mean_Abs_Var_Ratio_Dev"],
            })

    # 5. Reconciled Raw Generation Attrition + Privacy Audit across raw logs
    def audit_raw_logs_for(model_key: str) -> list[dict[str, Any]]:
        rows_out = []
        if model_key == "gpt":
            g = pd.read_csv(LOG_DIR / "gpt_generation_audit.csv")
            # Inspect manifests directly by domain/regime
            recs = []
            for mf in sorted((LOG_DIR / "chatgpt").rglob("manifest.json")):
                d = json.loads(mf.read_text(encoding="utf-8"))
                rej_p = mf.parent / "rejected.csv"
                val_p = mf.parent / "valid.csv"
                n_val = len(pd.read_csv(val_p)) if val_p.exists() else 0
                n_dup = int(pd.read_csv(val_p).duplicated().sum()) if val_p.exists() and n_val else 0
                n_rej = len(pd.read_csv(rej_p)) if rej_p.exists() else 0
                recs.append((d["domain"], d["regime"], n_val, n_dup, n_rej))
            rdf = pd.DataFrame(recs, columns=["domain", "regime", "valid", "dups", "rej"])
            for (dom, reg), grp in rdf.groupby(["domain", "regime"]):
                cons = pd.read_csv(SYN_DIR / "gpt" / f"{dom}_{reg}.csv")
                rows_out.append({
                    "Domain": dom,
                    "Model": "GPT-6 (Free Web UI)",
                    "Method": f"gpt_{reg}",
                    "Temperature": "uncontrolled",
                    "Attempts": len(grp),
                    "Raw_Valid_Sum": int(grp["valid"].sum()),
                    "Within_Batch_Dups": int(grp["dups"].sum()),
                    "Raw_Rejected_Sum": int(grp["rej"].sum()),
                    "Retained_N": len(cons),
                })
        elif model_key == "qwenmax":
            recs = []
            for mf in sorted((LOG_DIR / "qwen_max").rglob("manifest.json")):
                d = json.loads(mf.read_text(encoding="utf-8"))
                rej_p = mf.parent / "rejected.csv"
                val_p = mf.parent / "valid.csv"
                n_val = len(pd.read_csv(val_p)) if val_p.exists() else 0
                n_dup = int(pd.read_csv(val_p).duplicated().sum()) if val_p.exists() and n_val else 0
                n_rej = len(pd.read_csv(rej_p)) if rej_p.exists() else 0
                recs.append((d["domain"], d["regime"], n_val, n_dup, n_rej))
            rdf = pd.DataFrame(recs, columns=["domain", "regime", "valid", "dups", "rej"])
            for (dom, reg), grp in rdf.groupby(["domain", "regime"]):
                cons = pd.read_csv(SYN_DIR / "qwenmax" / f"{dom}_{reg}.csv")
                rows_out.append({
                    "Domain": dom,
                    "Model": "Qwen 3.8 Max (Thinking Web UI)",
                    "Method": f"qwenmax_{reg}",
                    "Temperature": "uncontrolled",
                    "Attempts": len(grp),
                    "Raw_Valid_Sum": int(grp["valid"].sum()),
                    "Within_Batch_Dups": int(grp["dups"].sum()),
                    "Raw_Rejected_Sum": int(grp["rej"].sum()),
                    "Retained_N": len(cons),
                })
        elif model_key == "nemotron_t07":
            ba = pd.read_csv(LOG_DIR / "nemotron" / "t0.7_baseline" / "batch_audit.csv")
            # Count raw + recovery attempts accurately per (domain, regime)
            raw_dirs = list((LOG_DIR / "nemotron" / "t0.7_baseline" / "raw_batches").rglob("manifest.json"))
            rec_dirs = list((LOG_DIR / "nemotron" / "t0.7_baseline" / "recovery_batches").iterdir())
            for dom in ("marketing", "airline"):
                for reg in ("r1_zeroshot", "r2_fewshot"):
                    sub = ba[ba["batch"].str.startswith(f"{dom}_{reg}_")]
                    n_raw = sum(1 for p in raw_dirs if f"{dom}_{reg}_" in str(p))
                    n_rec = sum(1 for p in rec_dirs if p.name.startswith(f"{dom}_{reg}_"))
                    cons = pd.read_csv(SYN_DIR / "nemotron" / f"{dom}_{reg}.csv")
                    rows_out.append({
                        "Domain": dom,
                        "Model": "Nemotron 3 Ultra 550B (OpenRouter)",
                        "Method": f"nemotron_{reg}",
                        "Temperature": "0.7",
                        "Attempts": n_raw + n_rec,
                        "Raw_Valid_Sum": int(sub["valid"].sum()),
                        "Within_Batch_Dups": int(sub["duplicates"].sum()),
                        "Raw_Rejected_Sum": int(sub["rejected"].sum()),
                        "Retained_N": len(cons),
                    })
        elif model_key == "nemotron_t02":
            ba = pd.read_csv(LOG_DIR / "nemotron" / "t0.2_ablation" / "batch_audit.csv")
            for dom in ("marketing", "airline"):
                sub = ba[ba["batch"].str.startswith(f"{dom}_r1_zeroshot_")]
                cons = pd.read_csv(SYN_DIR / "nemotron" / "temp_ablation" / f"{dom}_r1_zeroshot_t02.csv")
                rows_out.append({
                    "Domain": dom,
                    "Model": "Nemotron 3 Ultra 550B (OpenRouter)",
                    "Method": "nemotron_r1_zeroshot_t02",
                    "Temperature": "0.2",
                    "Attempts": len(sub),
                    "Raw_Valid_Sum": int(sub["valid"].sum()),
                    "Within_Batch_Dups": int(sub["duplicates"].sum()),
                    "Raw_Rejected_Sum": int(sub["rejected"].sum()),
                    "Retained_N": len(cons),
                })
        return rows_out

    for mk in ("gpt", "qwenmax", "nemotron_t07", "nemotron_t02"):
        reconciled_rows.extend(audit_raw_logs_for(mk))

    # Add partial T=1.0 Batch 1 documented provenance row
    t10_b1 = LOG_DIR / "nemotron" / "t1.0_ablation" / "raw_batches" / "marketing_r1_zeroshot_batch1" / "manifest.json"
    t10_r1 = LOG_DIR / "nemotron" / "t1.0_ablation" / "recovery_batches" / "marketing_r1_zeroshot_batch1_recovery1" / "manifest.json"
    if t10_b1.exists() and t10_r1.exists():
        m1 = json.loads(t10_b1.read_text(encoding="utf-8"))
        m2 = json.loads(t10_r1.read_text(encoding="utf-8"))
        reconciled_rows.append({
            "Domain": "marketing",
            "Model": "Nemotron 3 Ultra 550B (OpenRouter, Partial B1 Only)",
            "Method": "nemotron_r1_zeroshot_t10_partial_b1",
            "Temperature": "1.0",
            "Attempts": 2,
            "Raw_Valid_Sum": int(m1["valid_rows"] + m2["valid_rows"]),
            "Within_Batch_Dups": int(m1["duplicate_rows"] + m2["duplicate_rows"]),
            "Raw_Rejected_Sum": int(m1["rejected_rows"] + m2["rejected_rows"]),
            "Retained_N": 75,
        })

    # Write all 5 tables cleanly
    df_unc = pd.DataFrame(uncertainty_rows)
    df_beh = pd.DataFrame(behav_rows)
    df_var = pd.DataFrame(var_feat_rows)
    df_aut = pd.DataFrame(autopsy_rows)
    df_rec = pd.DataFrame(reconciled_rows)

    df_unc.to_csv(OUT_DIR / "part_a_uncertainty_and_models.csv", index=False)
    df_beh.to_csv(OUT_DIR / "part_a_behavioral_ablation.csv", index=False)
    df_var.to_csv(OUT_DIR / "part_a_feature_variance_ratios.csv", index=False)
    df_aut.to_csv(OUT_DIR / "part_a_qwen_r2_autopsy.csv", index=False)
    df_rec.to_csv(OUT_DIR / "part_a_reconciled_generation_audit.csv", index=False)

    print("\n=== QWEN R2 COLLAPSE AUTOPSY SUMMARY ===")
    show_a = ["Domain", "Method", "Target_Prev_Real_Pct", "Target_Prev_Syn_Pct", "LR_Coef_Cosine_vs_Real", "Sign_Flips_Count", "Sign_Flip_Features", "Mean_Var_Ratio", "Mean_Abs_Var_Ratio_Dev"]
    print(df_aut[show_a].to_string(index=False))

    print("\n=== RECONCILED RAW GENERATION ATTRITION AUDIT ===")
    print(df_rec.to_string(index=False))
    print(f"\nSaved 5 deep-analysis tables to: {OUT_DIR}")


if __name__ == "__main__":
    run_deep_analysis()
