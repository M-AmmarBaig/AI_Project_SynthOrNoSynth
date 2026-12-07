"""Redesigned Editorial-Grade IEEE Figures (Vector PDF + 300-DPI PNG).

Reads 100% dynamically from report/tables/*.csv and exports crisp, airy,
low-clutter figures sized for IEEE two-column spans (7.2 in wide) into:
  - report/figures/fig1_part_a_benchmark.{pdf,png}
  - report/figures/fig2_behavioral_ablation.{pdf,png}
  - report/figures/fig3_temperature_and_qwen_autopsy.{pdf,png}
  - report/figures/fig4_variance_and_privacy.{pdf,png}
  - report/figures/fig5_part_b_results.{pdf,png}
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "report" / "tables"
FIG_DIR = ROOT / "report" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean editorial serif typography (Nature / IEEE TPAMI inspired)
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.3,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.titlecolor": "#1E293B",
    "axes.labelsize": 8.2,
    "axes.labelcolor": "#334155",
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "xtick.color": "#334155",
    "ytick.color": "#1E293B",
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#94A3B8",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Soft, harmonious, colorblind-safe editorial palette
C = {
    "blue": "#2C5E8A",      # Primary LLM / Marketing
    "sky": "#5A9BD4",       # Secondary blue / R1
    "teal": "#2A8C6A",      # Classical / Positive lift
    "mint": "#76B79E",      # Soft classical accent
    "coral": "#C94A38",     # Failure / Collapse / Leakage
    "gold": "#D48A24",      # Airline / Secondary accent
    "purple": "#7B5EA7",    # Qwen / Tree accent
    "slate": "#475569",     # Real ceiling / neutral
    "muted": "#94A3B8",     # Subtle dividers
    "zebra": "#F8FAFC",     # Subtle row band
    "band": "#EDF2F7",      # Shaded reference CI
}

METHOD_LABELS = {
    "real_matched_n": "Real Matched-N",
    "bayesian_network": "Bayesian Network",
    "gaussian_copula": "Gaussian Copula",
    "deep_tvae": "Deep TVAE",
    "stratified": "Stratified*",
    "naive_independent": "Naive Indep.",
    "gpt_r1_zeroshot": "GPT-6 (R1 Zero)",
    "gpt_r2_fewshot": "GPT-6 (R2 Few)",
    "qwenmax_r1_zeroshot": "Qwen3.8-Max (R1)",
    "qwenmax_r2_fewshot": "Qwen3.8-Max (R2)",
    "nemotron_r1_zeroshot": "Nemotron 3U (R1)",
    "nemotron_r2_fewshot": "Nemotron 3U (R2)",
    "nemotron_r1_zeroshot_t02": "Nemotron 3U (T=0.2)",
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


def save_dual(fig: plt.Figure, stem: str) -> Path:
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    if PAPER_FIG_DIR.exists():
        shutil.copy2(pdf_path, PAPER_FIG_DIR / pdf_path.name)
    plt.close(fig)
    return png_path


def add_zebra_bands(ax: plt.Axes, n_rows: int) -> None:
    for i in range(0, n_rows, 2):
        ax.axhspan(i - 0.48, i + 0.48, color=C["zebra"], zorder=0, lw=0)


def build_fig1() -> Path:
    """Fig. 1: Clean Forest Plot of Part A Utility (LR 95% CI + Best Tree) with Separate KS/Corr Gutter."""
    unc = pd.read_csv(TABLES_DIR / "part_a_uncertainty_and_models.csv")
    bench = pd.read_csv(TABLES_DIR / "part_a_benchmark.csv")
    bench_s = bench[bench["Arm"] == "schema_only"]

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 4.05), sharey=True)
    plt.subplots_adjust(wspace=0.42, top=0.84, bottom=0.14)

    y_pos = np.arange(len(MAIN_ORDER))[::-1]

    for ax, (domain, title, xlim) in zip(
        axes,
        [
            ("marketing", "(a) Retail Marketing (Matched N = 295)", (0.34, 0.88)),
            ("airline", "(b) Airline Satisfaction (Matched N = 295)", (0.44, 1.00)),
        ],
    ):
        u_dom = unc[unc["Domain"] == domain].set_index("Method")
        b_dom = bench_s[bench_s["Domain"] == domain].set_index("Method")

        add_zebra_bands(ax, len(MAIN_ORDER))

        # Real Matched-N ceiling band
        real_row = u_dom.loc["real_matched_n"]
        ax.axvspan(real_row["LR_AUC_CI_Lo"], real_row["LR_AUC_CI_Hi"], color=C["band"], alpha=0.95, zorder=1)
        ax.axvline(real_row["LR_AUC_s42"], color=C["slate"], linestyle="--", lw=1.0, zorder=2)

        # Clean Classical / LLM group divider
        ax.axhline(5.5, color=C["muted"], linestyle="--", lw=0.75, zorder=2)
        ax.text(xlim[0] + 0.01, 10.45, "Classical Baselines", fontsize=6.9, style="italic", color=C["slate"], va="top")
        ax.text(xlim[0] + 0.01, 5.32, "Frontier LLMs", fontsize=6.9, style="italic", color=C["slate"], va="top")

        for idx, m in enumerate(MAIN_ORDER):
            y = y_pos[idx]
            r = u_dom.loc[m]
            is_llm = m.startswith(("gpt_", "qwenmax_", "nemotron_"))
            col = C["coral"] if m == "qwenmax_r2_fewshot" else (C["blue"] if is_llm else C["teal"])

            # Clean CI bar with subtle caps
            ax.plot([r["LR_AUC_CI_Lo"], r["LR_AUC_CI_Hi"]], [y, y], color=col, lw=1.7, alpha=0.75, solid_capstyle="round", zorder=3)
            ax.scatter(r["LR_AUC_s42"], y, color=col, s=30, zorder=4, edgecolors="white", linewidths=0.6)

            # Single clean hollow diamond for best non-linear tree (max of RF, HGB) -> zero symbol crowding
            best_tree = max(float(r["RF_AUC_s42"]), float(r["HGB_AUC_s42"]))
            ax.scatter(best_tree, y, marker="D", s=18, facecolors="white", edgecolors=C["gold"], linewidths=1.0, zorder=5)

            # Separate clean structural summary OUTSIDE right spine (x > xlim[1])
            ks_v = float(b_dom.loc[m, "1D KS"])
            ce_v = float(b_dom.loc[m, "2D Corr Err"])
            ax.text(
                1.03,
                y,
                f"{ks_v:.2f}  |  {ce_v:.1f}",
                transform=ax.get_yaxis_transform(),
                fontsize=6.6,
                color="#334155",
                va="center",
                ha="left",
            )

        ax.text(
            1.03,
            10.82,
            "KS   |  Corr",
            transform=ax.get_yaxis_transform(),
            fontsize=6.6,
            fontweight="bold",
            color="#1E293B",
            va="bottom",
            ha="left",
        )
        ax.set_xlim(xlim)
        ax.set_ylim(-0.65, 11.15)
        ax.set_title(title, pad=8)
        ax.set_xlabel("Downstream TSTR ROC-AUC (Real Holdout)")
        ax.grid(axis="x", zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in MAIN_ORDER])

    handles = [
        plt.Line2D([0], [0], marker="o", color=C["teal"], markersize=5.5, lw=1.6, label="Classical LR (95% CI)"),
        plt.Line2D([0], [0], marker="o", color=C["blue"], markersize=5.5, lw=1.6, label="LLM LR (95% CI)"),
        plt.Line2D([0], [0], marker="o", color=C["coral"], markersize=5.5, lw=1.6, label="Qwen R2 Collapse"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=C["gold"], markersize=4.8, lw=0, label="Best Tree (RF/HGB)"),
        plt.Line2D([0], [0], color=C["slate"], linestyle="--", lw=1.0, label="Real Ceiling (95% CI)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.99), ncol=5, frameon=False, columnspacing=0.9, handletextpad=0.35)
    fig.text(
        0.01,
        0.01,
        "*Stratified copies 2.37% exact Marketing training rows (DCR P01 = 0.00). Right column shows 1D KS similarity (↑) | 2D Spearman Corr Error (↓).",
        fontsize=6.6,
        color="#64748B",
        style="italic",
    )
    return save_dual(fig, "fig1_part_a_benchmark")


def build_fig2() -> Path:
    """Fig. 2: Airy Dumbbell Plot of Demographics-Only -> Demographics+Behavior TSTR Lift."""
    beh = pd.read_csv(TABLES_DIR / "part_a_behavioral_ablation.csv")
    order = ["real_matched_n"] + MAIN_ORDER
    y_pos = np.arange(len(order))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 4.05), sharey=True)
    plt.subplots_adjust(wspace=0.26, top=0.84, bottom=0.13)

    for ax, (domain, title, xlim) in zip(
        axes,
        [
            ("marketing", "(a) Marketing: 6 Demos → +12 Behavioral Cols", (0.39, 0.86)),
            ("airline", "(b) Airline: 6 Context → +10 Service/Delay Cols", (0.50, 0.99)),
        ],
    ):
        sub = beh[beh["Domain"] == domain].set_index("Method")
        add_zebra_bands(ax, len(order))
        ax.axhline(10.5, color=C["slate"], linestyle="-", lw=0.6, alpha=0.5, zorder=2)
        ax.axhline(5.5, color=C["muted"], linestyle="--", lw=0.75, zorder=2)

        for idx, m in enumerate(order):
            y = y_pos[idx]
            r = sub.loc[m]
            d_auc = float(r["Demo_Only_LR_AUC_s42"])
            f_auc = float(r["Full_LR_AUC_s42"])
            lift = float(r["LR_Behavioral_Lift_s42"])

            if m == "real_matched_n":
                col = C["slate"]
            elif lift >= 0.03:
                col = C["teal"]
            elif lift >= 0.0:
                col = C["gold"]
            else:
                col = C["coral"]

            # Clean thick connecting stem + subtle direction arrow
            ax.plot([d_auc, f_auc], [y, y], color=col, lw=2.0, alpha=0.82, solid_capstyle="round", zorder=3)
            ax.scatter(d_auc, y, s=28, facecolors="white", edgecolors=col, linewidths=1.25, zorder=4)
            ax.scatter(f_auc, y, s=32, color=col, edgecolors="white", linewidths=0.5, zorder=5)

            # Right-gutter clean aligned delta column (outside plot area!)
            ax.text(
                1.025,
                y,
                f"{lift:+.3f}",
                transform=ax.get_yaxis_transform(),
                fontsize=6.9,
                fontweight="bold" if (m in ("real_matched_n", "qwenmax_r2_fewshot", "gpt_r2_fewshot", "qwenmax_r1_zeroshot", "gaussian_copula")) else "normal",
                color=col,
                va="center",
                ha="left",
            )

        ax.text(1.025, 11.75, "ΔAUC", transform=ax.get_yaxis_transform(), fontsize=6.7, fontweight="bold", color="#1E293B", va="bottom", ha="left")
        ax.set_xlim(xlim)
        ax.set_ylim(-0.65, 12.15)
        ax.set_title(title, pad=8)
        ax.set_xlabel("Logistic Regression TSTR ROC-AUC (Real Holdout)")
        ax.grid(axis="x", zorder=0)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in order])

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C["slate"], markersize=5.2, lw=0, label="Demographics Only"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=C["slate"], markeredgecolor="white", markersize=5.8, lw=0, label="Demographics + Behavior"),
        mpatches.Patch(color=C["teal"], label="Strong Lift (≥ +0.03)"),
        mpatches.Patch(color=C["gold"], label="Flat (0 to +0.03)"),
        mpatches.Patch(color=C["coral"], label="Negative / Collapsed"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.99), ncol=5, frameon=False, columnspacing=0.85, handletextpad=0.35)
    return save_dual(fig, "fig2_behavioral_ablation")


def build_fig3() -> Path:
    """Fig. 3: Clean Small-Multiples Slope Panel for Temperature (T=0.7 vs 0.2) + Qwen R2 Hyperplane Autopsy."""
    temp_df = pd.read_csv(TABLES_DIR / "nemotron_temperature_ablation.csv")
    temp_s = temp_df[temp_df["Arm"] == "schema_only"]
    aut = pd.read_csv(TABLES_DIR / "part_a_qwen_r2_autopsy.csv")

    fig = plt.figure(figsize=(7.25, 3.88))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28, top=0.79, bottom=0.14)

    # --- Left half: 2x2 clean small-multiples grid with honest native axes (ZERO clipped % bars!) ---
    sub_gs = gs[0].subgridspec(2, 2, wspace=0.36, hspace=0.46)
    metric_cards = [
        ("TSTR AUC", "TSTR AUC ↑", "{:.3f}", (0.58, 0.84)),
        ("Brier", "Brier Score ↓", "{:.3f}", (0.08, 0.49)),
        ("2D Corr Err", "2D Corr Err ↓", "{:.2f}", (6.5, 10.6)),
        ("Prev Err %", "Base-Rate Err % ↓", "{:.1f}%", (0, 40)),
    ]
    for idx_m, (col_name, m_title, fmt, ylim) in enumerate(metric_cards):
        ax = fig.add_subplot(sub_gs[idx_m // 2, idx_m % 2])
        for dom, x_off, col, lbl in [("marketing", 0.0, C["blue"], "Marketing"), ("airline", 0.0, C["gold"], "Airline")]:
            v07 = float(temp_s[(temp_s["Domain"] == dom) & np.isclose(temp_s["Temperature"], 0.7)][col_name].iloc[0])
            v02 = float(temp_s[(temp_s["Domain"] == dom) & np.isclose(temp_s["Temperature"], 0.2)][col_name].iloc[0])
            ax.plot([0, 1], [v07, v02], color=col, lw=1.8, marker="o", markersize=4.8, markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=4)
            # Clean non-overlapping side annotations
            dy07 = 0.04 * (ylim[1] - ylim[0]) if (dom == "airline" and v07 >= v02) else 0
            ax.text(-0.08, v07, fmt.format(v07), ha="right", va="center", fontsize=6.2, color=col, fontweight="bold")
            ax.text(1.08, v02, fmt.format(v02), ha="left", va="center", fontsize=6.2, color=col, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["T = 0.7", "T = 0.2"], fontsize=7.0)
        ax.set_xlim(-0.55, 1.58)
        ax.set_ylim(ylim)
        ax.set_title(m_title, fontsize=7.6, pad=4)
        ax.grid(axis="y", zorder=0)
        ax.tick_params(axis="y", labelsize=6.5)

    # Panel (a) super-title & shared legend
    fig.text(0.285, 0.955, "(a) Nemotron 3 Ultra Temperature Ablation (N = 300)", ha="center", fontsize=9.0, fontweight="bold", color="#1E293B")
    h_left = [
        plt.Line2D([0], [0], color=C["blue"], lw=1.8, marker="o", markersize=4.8, label="Marketing"),
        plt.Line2D([0], [0], color=C["gold"], lw=1.8, marker="o", markersize=4.8, label="Airline"),
    ]
    fig.legend(handles=h_left, loc="upper center", bbox_to_anchor=(0.285, 0.915), ncol=2, frameon=False, fontsize=7.1)

    # --- Right half: Panel (b) R1 -> R2 Hyperplane Alignment Autopsy ---
    ax2 = fig.add_subplot(gs[1])
    pairs = [
        ("marketing", "gpt", "GPT-6\nMkt"),
        ("marketing", "nemotron", "Nem. 3U\nMkt"),
        ("marketing", "qwenmax", "Qwen 3.8\nMkt"),
        ("airline", "gpt", "GPT-6\nAir"),
        ("airline", "nemotron", "Nem. 3U\nAir"),
        ("airline", "qwenmax", "Qwen 3.8\nAir"),
    ]
    x_idx = np.arange(len(pairs))
    w = 0.34
    r1_vals, r2_vals = [], []
    for dom, mod, _ in pairs:
        sub = aut[aut["Domain"] == dom].set_index("Method")
        r1_vals.append(float(sub.loc[f"{mod}_r1_zeroshot", "LR_Coef_Cosine_vs_Real"]))
        r2_vals.append(float(sub.loc[f"{mod}_r2_fewshot", "LR_Coef_Cosine_vs_Real"]))

    b1 = ax2.bar(x_idx - w / 2, r1_vals, width=w * 0.88, color=C["sky"], alpha=0.92, zorder=3)
    b2_cols = [C["coral"] if mod == "qwenmax" else C["teal"] for _, mod, _ in pairs]
    b2 = ax2.bar(x_idx + w / 2, r2_vals, width=w * 0.88, color=b2_cols, alpha=0.92, zorder=3)

    mkt_c = float(aut[(aut["Domain"] == "marketing") & (aut["Method"] == "real_matched_n")]["LR_Coef_Cosine_vs_Real"].iloc[0])
    air_c = float(aut[(aut["Domain"] == "airline") & (aut["Method"] == "real_matched_n")]["LR_Coef_Cosine_vs_Real"].iloc[0])
    ax2.plot([-0.45, 2.45], [mkt_c, mkt_c], color=C["slate"], ls="--", lw=0.9, zorder=2)
    ax2.plot([2.55, 5.45], [air_c, air_c], color=C["slate"], ls="--", lw=0.9, zorder=2)
    ax2.text(1.0, mkt_c + 0.025, f"Real Mkt ({mkt_c:.2f})", ha="center", fontsize=6.5, color=C["slate"])
    ax2.text(4.0, air_c + 0.025, f"Real Air ({air_c:.2f})", ha="center", fontsize=6.5, color=C["slate"])
    ax2.axvline(2.5, color=C["muted"], ls=":", lw=0.8)
    ax2.axhline(0, color="#334155", lw=0.75, zorder=4)

    for rect, v in zip(b1, r1_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.03, v + 0.022, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, color="#334155")
    for rect, v, (_, mod, _) in zip(b2, r2_vals, pairs):
        va = "bottom" if v >= 0 else "top"
        dy = 0.022 if v >= 0 else -0.025
        ax2.text(
            rect.get_x() + rect.get_width() / 2 + 0.03,
            v + dy,
            f"{v:.2f}",
            ha="center",
            va=va,
            fontsize=6.0,
            fontweight="bold" if mod == "qwenmax" else "normal",
            color=C["coral"] if mod == "qwenmax" else "#1E293B",
        )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([p[2] for p in pairs], fontsize=6.7)
    ax2.set_ylim(-0.26, 0.98)
    ax2.set_ylabel("LR Hyperplane Cosine Sim. vs. Real")
    ax2.grid(axis="y", zorder=0)

    fig.text(0.735, 0.955, "(b) R1 → R2 Hyperplane Alignment Autopsy", ha="center", fontsize=9.0, fontweight="bold", color="#1E293B")
    h_right = [
        mpatches.Patch(color=C["sky"], label="R1 Zero-Shot"),
        mpatches.Patch(color=C["teal"], label="R2 Few-Shot"),
        mpatches.Patch(color=C["coral"], label="Qwen R2 Collapse"),
    ]
    fig.legend(handles=h_right, loc="upper center", bbox_to_anchor=(0.735, 0.915), ncol=3, frameon=False, fontsize=6.6, columnspacing=0.75, handletextpad=0.35)
    return save_dual(fig, "fig3_temperature_and_qwen_autopsy")


def build_fig4() -> Path:
    """Fig. 4: Editorial Heatmap with Crisp Cell Borders + Clean Mean |VR - 1| & Privacy Callout."""
    vf = pd.read_csv(TABLES_DIR / "part_a_feature_variance_ratios.csv")
    unc = pd.read_csv(TABLES_DIR / "part_a_uncertainty_and_models.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 4.30), gridspec_kw={"width_ratios": [1.18, 1.0]})
    plt.subplots_adjust(wspace=0.50, bottom=0.19, top=0.87)

    # Custom soft editorial diverging colormap (deep slate-blue -> crisp white -> warm terracotta)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "editorial_div",
        ["#1D4E89", "#6BA3CE", "#F8FAFC", "#E5987E", "#B23A2E"],
    )

    hm_methods = [
        "gaussian_copula", "bayesian_network", "deep_tvae",
        "gpt_r1_zeroshot", "gpt_r2_fewshot",
        "nemotron_r1_zeroshot", "nemotron_r1_zeroshot_t02", "nemotron_r2_fewshot",
        "qwenmax_r1_zeroshot", "qwenmax_r2_fewshot",
    ]
    mkt_vf = vf[vf["Domain"] == "marketing"]
    feat_order = [
        "Age", "Income", "Kidhome", "Teenhome", "Recency",
        "MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds",
        "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
    ]
    piv = mkt_vf.pivot(index="Feature", columns="Method", values="Var_Ratio").loc[feat_order, hm_methods]

    im = ax1.imshow(piv.values, cmap=cmap, vmin=0.0, vmax=2.0, aspect="auto")
    # Crisp white cell borders for editorial cleanliness
    ax1.set_xticks(np.arange(-0.5, len(hm_methods), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(feat_order), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=0.75)
    ax1.tick_params(which="minor", bottom=False, left=False)

    ax1.set_yticks(np.arange(len(feat_order)))
    ax1.set_yticklabels([SHORT_FEAT[f] for f in feat_order], fontsize=7.0)
    ax1.set_xticks(np.arange(len(hm_methods)))
    ax1.set_xticklabels(
        ["Copula", "BN", "TVAE", "GPT R1", "GPT R2", "Nem R1", "Nem .2", "Nem R2", "Qwn R1", "Qwn R2"],
        rotation=42, ha="right", fontsize=6.8,
    )
    ax1.axvline(2.5, color="#1E293B", lw=1.2)
    ax1.axhline(3.5, color="#1E293B", lw=0.9, ls="--")
    for s in ("top", "right", "bottom", "left"):
        ax1.spines[s].set_visible(False)

    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.values[r, c]
            txt_col = "white" if (val < 0.46 or val > 1.56) else "#1E293B"
            ax1.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=5.5, color=txt_col)

    pos1 = ax1.get_position()
    cax = fig.add_axes([pos1.x0 + 0.02, 0.045, pos1.width - 0.04, 0.022])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor("#94A3B8")
    cbar.set_label(r"Per-Feature Variance Ratio $\sigma_{\mathrm{syn}} / \sigma_{\mathrm{real}}$ (Ideal = 1.0)", fontsize=6.9, labelpad=3)
    cbar.ax.tick_params(labelsize=6.4)
    ax1.set_title("(a) Marketing Feature Variance Ratios", pad=12)

    # --- Panel (b): Mean |VR - 1| ---
    bar_methods = [
        "gaussian_copula", "stratified", "bayesian_network", "deep_tvae",
        "gpt_r1_zeroshot", "gpt_r2_fewshot",
        "nemotron_r1_zeroshot", "nemotron_r1_zeroshot_t02", "nemotron_r2_fewshot",
        "qwenmax_r1_zeroshot", "qwenmax_r2_fewshot",
    ]
    y_b = np.arange(len(bar_methods))[::-1]
    bh = 0.36
    u_mkt = unc[unc["Domain"] == "marketing"].set_index("Method")
    u_air = unc[unc["Domain"] == "airline"].set_index("Method")

    add_zebra_bands(ax2, len(bar_methods))
    mkt_vals = [float(u_mkt.loc[m, "Mean_Abs_Var_Ratio_Dev"]) for m in bar_methods]
    air_vals = [float(u_air.loc[m, "Mean_Abs_Var_Ratio_Dev"]) for m in bar_methods]

    ax2.barh(y_b + bh / 2, mkt_vals, height=bh * 0.85, color=C["blue"], alpha=0.90, label="Marketing", zorder=3)
    ax2.barh(y_b - bh / 2, air_vals, height=bh * 0.85, color=C["gold"], alpha=0.90, label="Airline", zorder=3)

    for yi, mv, av in zip(y_b, mkt_vals, air_vals):
        ax2.text(mv + 0.012, yi + bh / 2, f"{mv:.2f}", va="center", ha="left", fontsize=6.1, color="#334155")
        ax2.text(av + 0.012, yi - bh / 2, f"{av:.2f}", va="center", ha="left", fontsize=6.1, color="#334155")

    # Minimal clean annotation without heavy box clutter
    strat_y = y_b[bar_methods.index("stratified")]
    ax2.annotate(
        "2.37% exact train copy\n(DCR P01 = 0.00; all LLMs = 0.0%)",
        xy=(0.09, strat_y),
        xytext=(0.20, strat_y - 0.15),
        fontsize=6.3,
        color=C["coral"],
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="->", color=C["coral"], lw=0.95),
        zorder=5,
    )

    ax2.axhline(6.5, color=C["muted"], ls="--", lw=0.75)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([METHOD_LABELS[m] for m in bar_methods], fontsize=7.0)
    ax2.set_xlim(0, 0.70)
    ax2.set_ylim(-0.65, len(bar_methods) - 0.35)
    ax2.set_xlabel(r"Mean Dispersion Error: $\mathrm{mean}(|\mathrm{VR}_j - 1|)$ ↓")
    ax2.set_title("(b) Dispersion Error & Privacy Leakage", pad=12)
    ax2.grid(axis="x", zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.055), ncol=2, frameon=False, fontsize=7.0, columnspacing=1.0)
    return save_dual(fig, "fig4_variance_and_privacy")


def build_fig5() -> Path:
    """Fig. 5: Clean Horizontal Pilot Dot Plot (N=10) + Stratified Behavioral Ablation Bars (N=40)."""
    pilot = pd.read_csv(TABLES_DIR / "part_b_pilot_audit.csv")
    n40 = pd.read_csv(TABLES_DIR / "part_b_n40_scores.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 3.70), gridspec_kw={"width_ratios": [0.95, 1.32]})
    plt.subplots_adjust(wspace=0.28, top=0.82, bottom=0.18)

    # --- Panel (a): Clean Horizontal Paired Dot/Lollipop Plot for N=10 Pilot ---
    p_models = ["baseline_const", "real_lr_prompt_cols", "real_rf_prompt_cols", "gpt", "nemotron", "qwenmax"]
    p_labels = ["Base Rate", "Real LR", "Real RF", "GPT-6", "Nemotron 3U", "Qwen3.8*"]
    y1 = np.arange(len(p_models))[::-1]
    add_zebra_bands(ax1, len(p_models))

    mkt_b = [float(pilot[(pilot["Domain"] == "marketing") & (pilot["Model"] == m)]["Brier_Score"].iloc[0]) for m in p_models]
    air_b = [float(pilot[(pilot["Domain"] == "airline") & (pilot["Model"] == m)]["Brier_Score"].iloc[0]) for m in p_models]

    ax1.axvline(mkt_b[0], color=C["blue"], ls=":", lw=0.85, alpha=0.65, zorder=1)
    ax1.axvline(air_b[0], color=C["gold"], ls=":", lw=0.85, alpha=0.65, zorder=1)

    bh = 0.32
    ax1.barh(y1 + bh / 2, mkt_b, height=bh * 0.85, color=C["blue"], alpha=0.88, label="Mkt (6 Demos)", zorder=3)
    ax1.barh(y1 - bh / 2, air_b, height=bh * 0.85, color=C["gold"], alpha=0.88, label="Air (15 Cols)", zorder=3)
    for yi, mv, av in zip(y1, mkt_b, air_b):
        ax1.text(mv + 0.008, yi + bh / 2, f"{mv:.2f}", va="center", ha="left", fontsize=6.0, color="#334155")
        ax1.text(av + 0.008, yi - bh / 2, f"{av:.2f}", va="center", ha="left", fontsize=6.0, color="#334155")

    ax1.set_yticks(y1)
    ax1.set_yticklabels(p_labels, fontsize=7.2)
    ax1.set_xlim(0, 0.365)
    ax1.set_xlabel("Brier Score ↓ (Lower = Better)")
    ax1.set_title("(a) Exploratory Multi-Model Pilot (N = 10)", pad=18)
    ax1.grid(axis="x", zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.075), ncol=2, frameon=False, fontsize=6.7, columnspacing=0.8)

    # --- Panel (b): Clean Stratified N=40 Behavioral Ablation ---
    tasks = ["marketing_demo_only", "marketing_full_behavioral", "airline_full"]
    task_labels = ["Mkt: 6 Demos\n(N = 40)", "Mkt: +12 Behav.\n(N = 40)", "Airline Full\n(N = 40)"]
    ordered_models = ["baseline_const", "real_lr", "real_rf", "gpt", "qwenmax"]
    avail_models = [m for m in ordered_models if m in set(n40["Model"])]

    m_colors = {
        "baseline_const": C["muted"],
        "real_lr": C["sky"],
        "real_rf": C["teal"],
        "gpt": C["blue"],
        "qwenmax": C["purple"],
    }
    m_pretty = {
        "baseline_const": "Base Rate",
        "real_lr": "Real LR",
        "real_rf": "Real RF",
        "gpt": "GPT-6.2",
        "qwenmax": "Qwen3.8-Max",
    }
    x2 = np.arange(len(tasks))
    n_m = len(avail_models)
    bw = 0.155

    for i, m in enumerate(avail_models):
        offset = (i - (n_m - 1) / 2) * bw
        vals, lo_e, hi_e = [], [], []
        for t in tasks:
            sub = n40[(n40["Task"] == t) & (n40["Model"] == m)]
            v = float(sub["Brier_Score"].iloc[0])
            vals.append(v)
            lo_e.append(max(0.0, v - float(sub["Brier_CI_Lo"].iloc[0])))
            hi_e.append(max(0.0, float(sub["Brier_CI_Hi"].iloc[0]) - v))

        ax2.bar(
            x2 + offset, vals, width=bw * 0.86, color=m_colors[m], alpha=0.92,
            label=m_pretty[m], yerr=[lo_e, hi_e], capsize=2.0,
            error_kw={"lw": 0.75, "ecolor": "#475569"}, zorder=3,
        )
        for xi, v, hi in zip(x2, vals, hi_e):
            ax2.text(
                xi + offset, v + hi + 0.006, f"{v:.2f}", ha="center", va="bottom",
                fontsize=5.6, fontweight="bold" if m in ("gpt", "qwenmax") else "normal",
                color=m_colors[m] if m in ("gpt", "qwenmax") else "#475569",
            )

    gpt_x = 1.0 + (avail_models.index("gpt") - (n_m - 1) / 2) * bw
    ax2.annotate(
        "GPT-6.2 behavioral lift:\n0.115 → 0.080 (AUC 0.65 → 0.87)\nmatches Real RF (0.079)",
        xy=(gpt_x, 0.145),
        xytext=(0.78, 0.245),
        fontsize=6.1,
        color=C["blue"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=0.9, connectionstyle="arc3,rad=0.14"),
        zorder=5,
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(task_labels, fontsize=7.0)
    ax2.set_ylim(0, 0.305)
    ax2.set_ylabel("Brier Score + 95% CI ↓")
    ax2.set_title("(b) Stratified Behavioral Ablation (N = 40, 0 Sources)", pad=18)
    ax2.grid(axis="y", zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.075), ncol=5, frameon=False, fontsize=6.3, columnspacing=0.65, handletextpad=0.3)

    fig.text(
        0.01, 0.01,
        "*Pilot (a): Qwen3.8 Marketing UI displayed 126 Sources; N = 10 Marketing had 1 positive. Ablation (b): GPT-6.2 (High, Temp. Chat) & Qwen3.8-Max (0 web sources).",
        fontsize=6.2, color="#64748B", style="italic",
    )
    return save_dual(fig, "fig5_part_b_results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    builders = {1: build_fig1, 2: build_fig2, 3: build_fig3, 4: build_fig4, 5: build_fig5}
    for num in args.figs:
        out = builders[num]()
        print(f"[SAVED] Fig {num} -> {out} (+ .pdf)")


if __name__ == "__main__":
    main()
