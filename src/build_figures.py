"""Step 5 — Publication-Grade IEEE Two-Column Figures (300 DPI, Serif Typography).

Reads 100% dynamically from report/tables/*.csv and outputs crisp figures sized
for IEEE Transactions full-width spans (7.1 in wide):
  - report/figures/fig1_part_a_benchmark.png
  - report/figures/fig2_behavioral_ablation.png
  - report/figures/fig3_temperature_and_qwen_autopsy.png
  - report/figures/fig4_variance_and_privacy.png
  - report/figures/fig5_part_b_results.png  (generated via --figs 5 after N=40 LLM CSVs)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / "report" / "tables"
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean IEEE Transactions serif styling
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#333333",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.55,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Colorblind-safe muted academic palette
PALETTE = {
    "navy": "#1f4e79",
    "teal": "#1b7837",
    "blue": "#2b6cb0",
    "amber": "#c77c12",
    "crimson": "#b2182b",
    "purple": "#6a3d9a",
    "slate": "#4a5568",
    "light_gray": "#cbd5e0",
    "bg_band": "#f4f6f9",
}

METHOD_LABELS = {
    "real_matched_n": "Real Matched-N",
    "naive_independent": "Naive Indep.",
    "stratified": "Stratified*",
    "gaussian_copula": "Gaussian Copula",
    "bayesian_network": "Bayesian Net",
    "deep_tvae": "Deep TVAE",
    "gpt_r1_zeroshot": "GPT-6 (R1 Zero)",
    "gpt_r2_fewshot": "GPT-6 (R2 Few)",
    "nemotron_r1_zeroshot": "Nemotron 3U (R1)",
    "nemotron_r2_fewshot": "Nemotron 3U (R2)",
    "nemotron_r1_zeroshot_t02": "Nemotron 3U (T=0.2)",
    "qwenmax_r1_zeroshot": "Qwen 3.8 Max (R1)",
    "qwenmax_r2_fewshot": "Qwen 3.8 Max (R2)",
}

MAIN_ORDER = [
    "bayesian_network",
    "gaussian_copula",
    "deep_tvae",
    "stratified",
    "naive_independent",
    "gpt_r2_fewshot",
    "gpt_r1_zeroshot",
    "qwenmax_r1_zeroshot",
    "qwenmax_r2_fewshot",
    "nemotron_r1_zeroshot",
    "nemotron_r2_fewshot",
]

SHORT_FEAT = {
    "Age": "Age",
    "Income": "Income",
    "Kidhome": "Kids",
    "Teenhome": "Teens",
    "Recency": "Recency",
    "MntWines": "Wines",
    "MntFruits": "Fruits",
    "MntMeatProducts": "Meat",
    "MntFishProducts": "Fish",
    "MntSweetProducts": "Sweets",
    "MntGoldProds": "Gold",
    "NumDealsPurchases": "Deals",
    "NumWebPurchases": "Web #",
    "NumCatalogPurchases": "Catalog #",
    "NumStorePurchases": "Store #",
    "NumWebVisitsMonth": "Web Vis.",
}


def build_fig1() -> Path:
    """Fig. 1: Part A Utility (LR 95% CI + RF/HGB) & Structural Fidelity (KS / Corr Err)."""
    unc = pd.read_csv(TABLES_DIR / "part_a_uncertainty_and_models.csv")
    bench = pd.read_csv(TABLES_DIR / "part_a_benchmark.csv")
    bench_s = bench[bench["Arm"] == "schema_only"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.65), sharey=True)
    plt.subplots_adjust(wspace=0.28)

    y_pos = np.arange(len(MAIN_ORDER))[::-1]

    for ax, (domain, title, xlim) in zip(
        axes,
        [
            ("marketing", "(a) Retail Marketing (Matched N = 295)", (0.33, 0.96)),
            ("airline", "(b) Airline Satisfaction (Matched N = 295)", (0.40, 1.09)),
        ],
    ):
        u_dom = unc[unc["Domain"] == domain].set_index("Method")
        b_dom = bench_s[bench_s["Domain"] == domain].set_index("Method")

        # Real Matched-N reference ceiling band
        real_row = u_dom.loc["real_matched_n"]
        ax.axvspan(
            real_row["LR_AUC_CI_Lo"],
            real_row["LR_AUC_CI_Hi"],
            color="#e2e8f0",
            alpha=0.85,
            zorder=0,
        )
        ax.axvline(
            real_row["LR_AUC_s42"],
            color=PALETTE["slate"],
            linestyle="--",
            linewidth=1.0,
            zorder=1,
            label="Real Matched-N LR (95% CI)",
        )
        # Subtle separator between Classical (top 5) and LLMs (bottom 6)
        ax.axhline(5.5, color="#888888", linestyle=":", linewidth=0.8, zorder=1)
        ax.text(
            xlim[0] + 0.01,
            10.42,
            "Classical",
            fontsize=6.8,
            fontstyle="italic",
            color="#555555",
            va="top",
        )
        ax.text(
            xlim[0] + 0.01,
            5.32,
            "Frontier LLMs",
            fontsize=6.8,
            fontstyle="italic",
            color="#555555",
            va="top",
        )

        for idx, m in enumerate(MAIN_ORDER):
            y = y_pos[idx]
            r = u_dom.loc[m]
            is_llm = m.startswith(("gpt_", "qwenmax_", "nemotron_"))
            col = PALETTE["crimson"] if m == "qwenmax_r2_fewshot" else (PALETTE["navy"] if is_llm else PALETTE["teal"])

            # LR bootstrap 95% CI whisker + solid dot
            ax.plot(
                [r["LR_AUC_CI_Lo"], r["LR_AUC_CI_Hi"]],
                [y, y],
                color=col,
                linewidth=1.35,
                alpha=0.85,
                zorder=3,
            )
            ax.scatter(
                r["LR_AUC_s42"],
                y,
                color=col,
                s=24,
                zorder=4,
                edgecolors="white",
                linewidths=0.4,
            )
            # Non-linear RF (diamond) and HGB (triangle)
            ax.scatter(
                r["RF_AUC_s42"],
                y + 0.14,
                marker="D",
                s=13,
                facecolors="none",
                edgecolors=PALETTE["amber"],
                linewidths=0.9,
                zorder=5,
            )
            ax.scatter(
                r["HGB_AUC_s42"],
                y - 0.14,
                marker="^",
                s=14,
                facecolors="none",
                edgecolors=PALETTE["purple"],
                linewidths=0.9,
                zorder=5,
            )

            # Right-edge structural fidelity annotation: KS / CorrErr
            ks_val = b_dom.loc[m, "1D KS"]
            ce_val = b_dom.loc[m, "2D Corr Err"]
            ax.text(
                xlim[1] - 0.005,
                y,
                f"{ks_val:.2f} | {ce_val:.1f}",
                fontsize=6.3,
                color="#333333",
                va="center",
                ha="right",
                family="serif",
            )

        # Column header for right-side structural text
        ax.text(
            xlim[1] - 0.005,
            10.85,
            "KS | Corr",
            fontsize=6.4,
            fontweight="bold",
            color="#333333",
            va="bottom",
            ha="right",
        )
        ax.set_xlim(xlim)
        ax.set_ylim(-0.7, 11.2)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Downstream TSTR ROC-AUC (Real Holdout Test)")
        ax.grid(axis="x", zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in MAIN_ORDER])

    # Shared top legend
    handles = [
        plt.Line2D([0], [0], marker="o", color=PALETTE["teal"], markersize=5, lw=1.3, label="Classical LR (95% CI)"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["navy"], markersize=5, lw=1.3, label="LLM LR (95% CI)"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["crimson"], markersize=5, lw=1.3, label="Qwen R2 Collapse"),
        plt.Line2D([0], [0], marker="D", color="none", markeredgecolor=PALETTE["amber"], markersize=4.5, lw=0, label="RF TSTR"),
        plt.Line2D([0], [0], marker="^", color="none", markeredgecolor=PALETTE["purple"], markersize=4.5, lw=0, label="HGB TSTR"),
        plt.Line2D([0], [0], color=PALETTE["slate"], linestyle="--", lw=1.0, label="Real Ceiling"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.03),
        ncol=6,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.text(
        0.01,
        -0.02,
        "*Stratified exhibits 2.37% exact training-row copying on Marketing (DCR P01 = 0.000). Right annotations report 1D KS similarity | 2D Spearman Corr Error.",
        fontsize=6.5,
        color="#555555",
        style="italic",
    )

    out = FIG_DIR / "fig1_part_a_benchmark.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig2() -> Path:
    """Fig. 2: Demographics-Only vs. Demographics+Behavior TSTR Lift Dumbbell Plot."""
    beh = pd.read_csv(TABLES_DIR / "part_a_behavioral_ablation.csv")
    order = ["real_matched_n"] + MAIN_ORDER
    y_pos = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.65), sharey=True)
    plt.subplots_adjust(wspace=0.14)

    for ax, (domain, title, xlim) in zip(
        axes,
        [
            ("marketing", "(a) Marketing: 6 Demos → +12 Behavioral Cols", (0.37, 0.90)),
            ("airline", "(b) Airline: 6 Context → +10 Service/Delay Cols", (0.48, 1.03)),
        ],
    ):
        sub = beh[beh["Domain"] == domain].set_index("Method")

        ax.axhline(10.5, color="#888888", linestyle="-", linewidth=0.7, alpha=0.6)
        ax.axhline(5.5, color="#888888", linestyle=":", linewidth=0.8)

        for idx, m in enumerate(order):
            y = y_pos[idx]
            r = sub.loc[m]
            d_auc = float(r["Demo_Only_LR_AUC_s42"])
            f_auc = float(r["Full_LR_AUC_s42"])
            lift = float(r["LR_Behavioral_Lift_s42"])

            if m == "real_matched_n":
                col = PALETTE["slate"]
            elif lift >= 0.03:
                col = PALETTE["teal"]
            elif lift >= 0.0:
                col = PALETTE["amber"]
            else:
                col = PALETTE["crimson"]

            # Connecting arrow/segment
            ax.annotate(
                "",
                xy=(f_auc, y),
                xytext=(d_auc, y),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.45, mutation_scale=8.5, shrinkA=2.5, shrinkB=2.5),
                zorder=3,
            )
            ax.scatter(d_auc, y, s=22, facecolors="white", edgecolors=col, linewidths=1.1, zorder=4)
            ax.scatter(f_auc, y, s=22, color=col, zorder=4)

            # Place lift label cleanly on the right of max(d_auc, f_auc)
            hi = max(d_auc, f_auc)
            ax.text(
                hi + 0.012,
                y,
                f"{lift:+.3f}",
                fontsize=6.7,
                fontweight="bold" if (m in ("real_matched_n", "qwenmax_r2_fewshot", "gpt_r2_fewshot", "qwenmax_r1_zeroshot")) else "normal",
                color=col,
                va="center",
                ha="left",
            )

        ax.set_xlim(xlim)
        ax.set_ylim(-0.7, 11.7)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Logistic Regression TSTR ROC-AUC (Real Holdout)")
        ax.grid(axis="x", zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in order])

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#333333", markersize=5, label="Demographics Only"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#333333", markeredgecolor="#333333", markersize=5, label="Demographics + Behavior"),
        mpatches.Patch(color=PALETTE["teal"], label="Strong Lift (>= +0.03)"),
        mpatches.Patch(color=PALETTE["amber"], label="Weak Lift (0 to +0.03)"),
        mpatches.Patch(color=PALETTE["crimson"], label="Collapsed / Negative Lift"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.03),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    out = FIG_DIR / "fig2_behavioral_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig3() -> Path:
    """Fig. 3: (a) Nemotron T=0.7 -> T=0.2 Relative Impact & (b) Qwen R2 Collapse vs GPT-6 R2 Mechanism."""
    temp_df = pd.read_csv(TABLES_DIR / "nemotron_temperature_ablation.csv")
    temp_s = temp_df[temp_df["Arm"] == "schema_only"].copy()
    aut = pd.read_csv(TABLES_DIR / "part_a_qwen_r2_autopsy.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.55), gridspec_kw={"width_ratios": [1.10, 1.0]})
    plt.subplots_adjust(wspace=0.28, top=0.84)

    # --- Panel (a): Relative % change moving T=0.7 -> T=0.2 (positive = improvement, negative = degradation) ---
    metric_specs = [
        ("TSTR AUC", True, "TSTR AUC"),
        ("1D KS", True, "1D KS Sim."),
        ("2D Corr Err", False, "2D Corr Fid."),
        ("Prev Err %", False, "Base-Rate Calib."),
        ("Brier", False, "Brier Calib."),
    ]
    y_idx = np.arange(len(metric_specs))[::-1]
    bar_h = 0.34

    for dom, offset, color, lbl in [
        ("marketing", +bar_h / 2, PALETTE["navy"], "Marketing"),
        ("airline", -bar_h / 2, PALETTE["amber"], "Airline"),
    ]:
        t07 = temp_s[(temp_s["Domain"] == dom) & (np.isclose(temp_s["Temperature"], 0.7))].iloc[0]
        t02 = temp_s[(temp_s["Domain"] == dom) & (np.isclose(temp_s["Temperature"], 0.2))].iloc[0]

        pct_changes = []
        annots = []
        for col_name, higher_better, _ in metric_specs:
            v07, v02 = float(t07[col_name]), float(t02[col_name])
            if higher_better:
                pct = 100.0 * (v02 - v07) / (abs(v07) + 1e-9)
            else:
                pct = -100.0 * (v02 - v07) / (abs(v07) + 1e-9)
            pct_changes.append(pct)
            if col_name == "Prev Err %":
                annots.append(f"{v07:.1f}→{v02:.1f}%")
            elif col_name == "2D Corr Err":
                annots.append(f"{v07:.2f}→{v02:.2f}")
            else:
                annots.append(f"{v07:.3f}→{v02:.3f}")

        disp_vals = [max(v, -115.0) for v in pct_changes]
        ax1.barh(
            y_idx + offset,
            disp_vals,
            height=bar_h * 0.88,
            color=color,
            alpha=0.88,
            label=lbl,
            zorder=3,
        )
        for yi, dv, raw_pct, ann in zip(y_idx, disp_vals, pct_changes, annots):
            if dv >= 0:
                ax1.text(dv + 3.0, yi + offset, f"{ann}", fontsize=6.1, va="center", ha="left", color="#222222")
            else:
                suffix = f" ({raw_pct:.0f}%)" if raw_pct < -115.0 else ""
                ax1.text(dv - 3.0, yi + offset, f"{ann}{suffix}", fontsize=6.0, va="center", ha="right", color="#222222")

    ax1.axvline(0, color="#222222", linewidth=0.9, zorder=4)
    ax1.set_yticks(y_idx)
    ax1.set_yticklabels([m[2] for m in metric_specs])
    ax1.set_xlim(-225, 72)
    ax1.set_xlabel("Relative Change: T = 0.7 → T = 0.2 (%)\n(Negative = Degradation at Lower Temp)")
    ax1.set_title("(a) Nemotron 3 Ultra Temp. Ablation (N = 300)", pad=18)
    ax1.grid(axis="x", zorder=0)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.07),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        columnspacing=1.0,
    )

    # --- Panel (b): LR Coefficient Cosine Similarity vs Real Train (R1 -> R2 across LLMs) ---
    pairs = [
        ("marketing", "gpt", "GPT-6\n(Mkt)"),
        ("marketing", "nemotron", "Nem. 3U\n(Mkt)"),
        ("marketing", "qwenmax", "Qwen 3.8\n(Mkt)"),
        ("airline", "gpt", "GPT-6\n(Air)"),
        ("airline", "nemotron", "Nem. 3U\n(Air)"),
        ("airline", "qwenmax", "Qwen 3.8\n(Air)"),
    ]
    x_idx = np.arange(len(pairs))
    w = 0.36
    r1_vals, r2_vals = [], []
    for dom, mod, _ in pairs:
        sub = aut[aut["Domain"] == dom].set_index("Method")
        r1_vals.append(float(sub.loc[f"{mod}_r1_zeroshot", "LR_Coef_Cosine_vs_Real"]))
        r2_vals.append(float(sub.loc[f"{mod}_r2_fewshot", "LR_Coef_Cosine_vs_Real"]))

    b1 = ax2.bar(x_idx - w / 2, r1_vals, width=w * 0.92, color=PALETTE["blue"], alpha=0.88, zorder=3)
    # Highlight Qwen 3.8 Max R2 collapse specifically in crimson; other R2 in teal
    b2_colors = [PALETTE["crimson"] if mod == "qwenmax" else PALETTE["teal"] for _, mod, _ in pairs]
    b2 = ax2.bar(x_idx + w / 2, r2_vals, width=w * 0.92, color=b2_colors, alpha=0.90, zorder=3)

    mkt_ceil = float(aut[(aut["Domain"] == "marketing") & (aut["Method"] == "real_matched_n")]["LR_Coef_Cosine_vs_Real"].iloc[0])
    air_ceil = float(aut[(aut["Domain"] == "airline") & (aut["Method"] == "real_matched_n")]["LR_Coef_Cosine_vs_Real"].iloc[0])
    ax2.plot([-0.45, 2.45], [mkt_ceil, mkt_ceil], color=PALETTE["slate"], linestyle="--", lw=0.9, zorder=2)
    ax2.plot([2.55, 5.45], [air_ceil, air_ceil], color=PALETTE["slate"], linestyle="--", lw=0.9, zorder=2)
    ax2.text(1.0, mkt_ceil + 0.025, f"Real Mkt ({mkt_ceil:.2f})", ha="center", fontsize=6.3, color=PALETTE["slate"])
    ax2.text(4.0, air_ceil + 0.025, f"Real Air ({air_ceil:.2f})", ha="center", fontsize=6.3, color=PALETTE["slate"])
    ax2.axvline(2.5, color="#999999", linestyle=":", lw=0.8)
    ax2.axhline(0, color="#222222", lw=0.8, zorder=4)

    for rect, v in zip(b1, r1_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.02, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.7)
    for rect, v, (_, mod, _) in zip(b2, r2_vals, pairs):
        va = "bottom" if v >= 0 else "top"
        dy = 0.02 if v >= 0 else -0.025
        ax2.text(
            rect.get_x() + rect.get_width() / 2 + 0.02,
            v + dy,
            f"{v:.2f}",
            ha="center",
            va=va,
            fontsize=5.7,
            fontweight="bold" if mod == "qwenmax" else "normal",
            color=PALETTE["crimson"] if mod == "qwenmax" else "#222222",
        )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([p[2] for p in pairs], fontsize=6.4)
    ax2.set_ylim(-0.26, 1.00)
    ax2.set_ylabel("LR Decision-Boundary Cosine Sim. vs. Real")
    ax2.set_title("(b) R1 → R2 Hyperplane Alignment Autopsy", pad=18)
    ax2.grid(axis="y", zorder=0)
    handles2 = [
        mpatches.Patch(color=PALETTE["blue"], label="R1 Zero-Shot"),
        mpatches.Patch(color=PALETTE["teal"], label="R2 Few-Shot"),
        mpatches.Patch(color=PALETTE["crimson"], label="Qwen R2 Collapse"),
    ]
    ax2.legend(
        handles=handles2,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.07),
        ncol=3,
        frameon=False,
        fontsize=6.2,
        columnspacing=0.7,
        handletextpad=0.35,
    )

    out = FIG_DIR / "fig3_temperature_and_qwen_autopsy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig4() -> Path:
    """Fig. 4: (a) Marketing Per-Feature Variance Ratio Heatmap & (b) Mean |VR - 1| + Privacy Audit."""
    vf = pd.read_csv(TABLES_DIR / "part_a_feature_variance_ratios.csv")
    unc = pd.read_csv(TABLES_DIR / "part_a_uncertainty_and_models.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 4.15), gridspec_kw={"width_ratios": [1.18, 1.0]})
    plt.subplots_adjust(wspace=0.48, bottom=0.19, top=0.88)

    # --- Panel (a): Marketing Per-Feature Variance Ratio Heatmap ---
    hm_methods = [
        "gaussian_copula",
        "bayesian_network",
        "deep_tvae",
        "gpt_r1_zeroshot",
        "gpt_r2_fewshot",
        "nemotron_r1_zeroshot",
        "nemotron_r1_zeroshot_t02",
        "nemotron_r2_fewshot",
        "qwenmax_r1_zeroshot",
        "qwenmax_r2_fewshot",
    ]
    mkt_vf = vf[vf["Domain"] == "marketing"]
    feat_order = [
        "Age", "Income", "Kidhome", "Teenhome", "Recency",
        "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds",
        "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
    ]
    piv = mkt_vf.pivot(index="Feature", columns="Method", values="Var_Ratio").loc[feat_order, hm_methods]

    im = ax1.imshow(piv.values, cmap="RdBu_r", vmin=0.0, vmax=2.0, aspect="auto")
    ax1.set_yticks(np.arange(len(feat_order)))
    ax1.set_yticklabels([SHORT_FEAT[f] for f in feat_order], fontsize=6.8)
    ax1.set_xticks(np.arange(len(hm_methods)))
    short_m = [
        "Copula", "BN", "TVAE",
        "GPT R1", "GPT R2",
        "Nem R1", "Nem .2", "Nem R2",
        "Qwn R1", "Qwn R2",
    ]
    ax1.set_xticklabels(short_m, rotation=42, ha="right", fontsize=6.6)
    ax1.axvline(2.5, color="#222222", linewidth=1.1)
    ax1.axhline(3.5, color="#222222", linewidth=0.8, linestyle="--")

    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.values[r, c]
            txt_col = "white" if (val < 0.48 or val > 1.55) else "#111111"
            ax1.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=5.3, color=txt_col)

    # Clean horizontal colorbar placed BELOW Panel (a) so ZERO collision with Panel (b) y-labels
    pos1 = ax1.get_position()
    cax = fig.add_axes([pos1.x0 + 0.02, 0.04, pos1.width - 0.04, 0.024])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_label(r"Per-Feature Variance Ratio $\sigma_{\mathrm{syn}} / \sigma_{\mathrm{real}}$ (Ideal = 1.0)", fontsize=6.7, labelpad=2)
    cbar.ax.tick_params(labelsize=6.2)
    ax1.set_title("(a) Marketing Feature Variance Ratios", pad=12)

    # --- Panel (b): Mean |Var Ratio - 1| across Marketing & Airline + Exact Train Copying ---
    bar_methods = [
        "gaussian_copula",
        "stratified",
        "bayesian_network",
        "deep_tvae",
        "gpt_r1_zeroshot",
        "gpt_r2_fewshot",
        "nemotron_r1_zeroshot",
        "nemotron_r1_zeroshot_t02",
        "nemotron_r2_fewshot",
        "qwenmax_r1_zeroshot",
        "qwenmax_r2_fewshot",
    ]
    y_b = np.arange(len(bar_methods))[::-1]
    bh = 0.36
    u_mkt = unc[unc["Domain"] == "marketing"].set_index("Method")
    u_air = unc[unc["Domain"] == "airline"].set_index("Method")

    mkt_vals = [float(u_mkt.loc[m, "Mean_Abs_Var_Ratio_Dev"]) for m in bar_methods]
    air_vals = [float(u_air.loc[m, "Mean_Abs_Var_Ratio_Dev"]) for m in bar_methods]

    ax2.barh(y_b + bh / 2, mkt_vals, height=bh * 0.88, color=PALETTE["navy"], alpha=0.88, label="Marketing", zorder=3)
    ax2.barh(y_b - bh / 2, air_vals, height=bh * 0.88, color=PALETTE["amber"], alpha=0.88, label="Airline", zorder=3)

    for yi, mv, av in zip(y_b, mkt_vals, air_vals):
        ax2.text(mv + 0.01, yi + bh / 2, f"{mv:.2f}", va="center", ha="left", fontsize=5.9, color="#222222")
        ax2.text(av + 0.01, yi - bh / 2, f"{av:.2f}", va="center", ha="left", fontsize=5.9, color="#222222")

    strat_y = y_b[bar_methods.index("stratified")]
    ax2.annotate(
        "2.37% exact train copy\n(DCR P01 = 0.000;\nall LLMs = 0.0%)",
        xy=(0.08, strat_y),
        xytext=(0.24, strat_y - 0.65),
        fontsize=6.1,
        color=PALETTE["crimson"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec=PALETTE["crimson"], lw=0.7),
        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.9),
        zorder=5,
    )

    ax2.axhline(6.5, color="#888888", linestyle=":", lw=0.8)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([METHOD_LABELS[m] for m in bar_methods], fontsize=6.7)
    ax2.set_xlim(0, 0.70)
    ax2.set_xlabel(r"Mean Dispersion Error: $\mathrm{mean}(|\sigma_{\mathrm{syn}}/\sigma_{\mathrm{real}} - 1|)$ $\downarrow$")
    ax2.set_title("(b) Aggregate Dispersion Error & Leakage", pad=12)
    ax2.grid(axis="x", zorder=0)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.055),
        ncol=2,
        frameon=False,
        fontsize=6.7,
        columnspacing=1.0,
    )

    out = FIG_DIR / "fig4_variance_and_privacy.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig5() -> Path:
    """Fig. 5: Part B Individual Outcome Prediction (N=10 Multi-Model Pilot + N=40 Behavioral Ablation)."""
    pilot = pd.read_csv(TABLES_DIR / "part_b_pilot_audit.csv")
    n40 = pd.read_csv(TABLES_DIR / "part_b_n40_scores.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.60), gridspec_kw={"width_ratios": [1.0, 1.25]})
    plt.subplots_adjust(wspace=0.25, top=0.82, bottom=0.18)

    # --- Panel (a): N=10 Multi-Model Exploratory Pilot (Brier Score) ---
    p_models = ["baseline_const", "real_lr_prompt_cols", "real_rf_prompt_cols", "gpt", "nemotron", "qwenmax"]
    p_labels = ["Base\nRate", "Real\nLR", "Real\nRF", "GPT-6", "Nemotron\n3U", "Qwen\n3.8*"]
    x1 = np.arange(len(p_models))
    w = 0.36
    mkt_b = [float(pilot[(pilot["Domain"] == "marketing") & (pilot["Model"] == m)]["Brier_Score"].iloc[0]) for m in p_models]
    air_b = [float(pilot[(pilot["Domain"] == "airline") & (pilot["Model"] == m)]["Brier_Score"].iloc[0]) for m in p_models]

    ax1.bar(x1 - w / 2, mkt_b, width=w * 0.92, color=PALETTE["navy"], alpha=0.88, label="Marketing (6 Demos)", zorder=3)
    ax1.bar(x1 + w / 2, air_b, width=w * 0.92, color=PALETTE["amber"], alpha=0.88, label="Airline (All 15 Cols)", zorder=3)
    for xi, mv, av in zip(x1, mkt_b, air_b):
        ax1.text(xi - w / 2, mv + 0.006, f"{mv:.2f}", ha="center", va="bottom", fontsize=5.7, color="#222222")
        ax1.text(xi + w / 2, av + 0.006, f"{av:.2f}", ha="center", va="bottom", fontsize=5.7, color="#222222")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(p_labels, fontsize=6.5)
    ax1.set_ylim(0, 0.355)
    ax1.set_ylabel("Brier Score (Lower = Better)")
    ax1.set_title("(a) Exploratory Multi-Model Pilot (N = 10)", pad=18)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.075),
        ncol=2,
        frameon=False,
        fontsize=6.4,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    # --- Panel (b): N=40 Stratified Benchmark across 3 tasks (Brier with 95% CIs + AUC annotations) ---
    tasks = ["marketing_demo_only", "marketing_full_behavioral", "airline_full"]
    task_labels = ["Mkt: 6 Demos\n(N = 40)", "Mkt: +12 Behav.\n(N = 40)", "Airline Full\n(N = 40)"]
    ordered_models = ["baseline_const", "real_lr", "real_rf", "gpt", "qwenmax", "nemotron"]
    avail_models = [m for m in ordered_models if m in set(n40["Model"])]

    m_colors = {
        "baseline_const": PALETTE["slate"],
        "real_lr": "#43a2ca",
        "real_rf": PALETTE["teal"],
        "gpt": PALETTE["navy"],
        "qwenmax": PALETTE["purple"],
        "nemotron": PALETTE["amber"],
    }
    m_pretty = {
        "baseline_const": "Base Rate",
        "real_lr": "Real LR",
        "real_rf": "Real RF",
        "gpt": "GPT-6.2",
        "qwenmax": "Qwen 3.8 Max",
        "nemotron": "Nemotron 3U",
    }
    x2 = np.arange(len(tasks))
    n_m = len(avail_models)
    bw = min(0.78 / max(n_m, 1), 0.165)

    for i, m in enumerate(avail_models):
        offset = (i - (n_m - 1) / 2) * bw
        vals, lo_e, hi_e, aucs = [], [], [], []
        for t in tasks:
            sub = n40[(n40["Task"] == t) & (n40["Model"] == m)]
            if len(sub):
                v = float(sub["Brier_Score"].iloc[0])
                lo = max(0.0, v - float(sub["Brier_CI_Lo"].iloc[0]))
                hi = max(0.0, float(sub["Brier_CI_Hi"].iloc[0]) - v)
                a = float(sub["ROC_AUC"].iloc[0])
            else:
                v, lo, hi, a = np.nan, 0.0, 0.0, np.nan
            vals.append(v)
            lo_e.append(lo)
            hi_e.append(hi)
            aucs.append(a)

        ax2.bar(
            x2 + offset,
            vals,
            width=bw * 0.88,
            color=m_colors.get(m, PALETTE["crimson"]),
            alpha=0.90,
            label=m_pretty.get(m, m),
            yerr=[lo_e, hi_e],
            capsize=2.0,
            error_kw={"lw": 0.75, "ecolor": "#333333"},
            zorder=3,
        )
        # Print exact Brier score cleanly above each CI cap
        for xi, v, hi in zip(x2, vals, hi_e):
            if np.isfinite(v):
                ax2.text(
                    xi + offset,
                    v + hi + 0.006,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.4,
                    fontweight="bold" if m in ("gpt", "qwenmax") else "normal",
                    color=m_colors.get(m, "#222222") if m in ("gpt", "qwenmax") else "#333333",
                )

    # Crisp behavioral-gain callout highlighting GPT-6.2 jump (0.115 -> 0.080, AUC 0.65 -> 0.87)
    ax2.annotate(
        "GPT-6.2 behavioral lift:\nBrier 0.115→0.080 (AUC 0.65→0.87),\nmatching Real RF (0.079)",
        xy=(1.0 + (avail_models.index("gpt") - (n_m - 1) / 2) * bw, 0.145),
        xytext=(0.70, 0.252),
        fontsize=5.8,
        color=PALETTE["navy"],
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f0f5fa", ec=PALETTE["navy"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.85, connectionstyle="arc3,rad=0.12"),
        zorder=5,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(task_labels, fontsize=6.7)
    ax2.set_ylim(0, 0.315)
    ax2.set_ylabel("Brier Score + 95% Bootstrap CI (Lower = Better)")
    ax2.set_title("(b) Stratified Behavioral Ablation (N = 40, 0 Web Sources)", pad=18)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.075),
        ncol=5,
        frameon=False,
        fontsize=6.1,
        columnspacing=0.65,
        handletextpad=0.3,
    )

    fig.text(
        0.01,
        0.01,
        "*Pilot (a): Qwen 3.8 Marketing UI displayed 126 Sources; N = 10 Marketing had 1 positive. Benchmark (b): GPT-6.2 (High, Temp. Chat) & Qwen 3.8 Max (Thinking, 0 web sources).",
        fontsize=6.0,
        color="#555555",
        style="italic",
    )

    out = FIG_DIR / "fig5_part_b_results.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--figs",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4],
        help="Figure numbers to generate (1-5). Default: 1 2 3 4.",
    )
    args = parser.parse_args()

    builders = {
        1: build_fig1,
        2: build_fig2,
        3: build_fig3,
        4: build_fig4,
        5: build_fig5,
    }
    for num in args.figs:
        if num not in builders:
            raise ValueError(f"Unknown figure number: {num}")
        out = builders[num]()
        print(f"[SAVED] Fig {num} -> {out}")


if __name__ == "__main__":
    main()
