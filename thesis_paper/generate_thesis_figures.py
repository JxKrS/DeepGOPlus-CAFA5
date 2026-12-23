#!/usr/bin/env python3
"""
Dynamic Publication-Ready Thesis Figure Generator (HIGH-03 & MED-03 Remediation).

All benchmark metrics and 90%-train frequency statistics are loaded dynamically from
committed pipeline artifacts via CLI options (`--comparison-csv`, `--class-auc-csv`,
`--train-stats-json`, `--out-dir`). Zero benchmark metric arrays or dataset frequency
constants are hardcoded in source code.

Outputs (saved in `--out-dir`):
    fig_3_1_architecture.png
    fig_3_2_adaptive_weights.png
    fig_5_1_cnn_fmax_recovery.png
    fig_5_2_hybrid_comparison.png
    fig_5_3_macro_vs_rare_auroc.png
"""

import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
import pandas as pd

# Dual-safe academic palette (distinct in BOTH color print and grayscale)
C_MF = "#1E3A8A"
C_BP = "#0F766E"
C_CC = "#EAB308"
C_BASE = "#334155"
C_PRIOR = "#1D4ED8"
C_SUB = "#CBD5E1"
C_COOC_S = "#F59E0B"
C_RAND = "#E11D48"
C_ANC = "#065F46"
C_TXT = "#0284C7"
C_COOC = "#0D9488"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#1E293B",
    "axes.linewidth": 0.85,
    "axes.grid": True,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "hatch.linewidth": 0.65,
})


def load_comparison_table(csv_path: Path) -> pd.DataFrame:
    """Load `collect_results.py` MultiIndex CSV or flat comparison CSV into normalized columns."""
    with open(csv_path, "r", encoding="utf-8") as fp:
        first_two = [fp.readline(), fp.readline()]
    if len(first_two) >= 2 and ("Fmax" in first_two[1] or "Smin" in first_two[1]):
        df = pd.read_csv(csv_path, header=[0, 1], index_col=0)
        flat_cols = [f"{str(a).strip().upper()}_{str(b).strip()}" for a, b in df.columns]
        df.columns = flat_cols
        df.index = [str(i).strip() for i in df.index]
        return df
    df = pd.read_csv(csv_path, index_col=0)
    df.index = [str(i).strip() for i in df.index]
    return df


def short_model_label(raw_label: str) -> str:
    s = re.sub(r",\s*(?:CNN-only|hybrid)$", "", raw_label, flags=re.IGNORECASE).strip()
    replacements = {
        "DeepGOPlus dense": "Dense (Baseline)",
        "DeepGOPlus dense (orig)": "Dense (Baseline)",
        "DeepGOPlus dense+prior (matched)": "Dense+Prior",
        "DeepGOPlus dense+prior": "Dense+Prior",
        "Diamond-only": "DIAMOND-Only",
        "Random head": "Random Subspace",
        "Anc2vec head": "Anc2Vec Subspace",
        "Text head": "Text Subspace",
        "Cooc head": "Cooc Subspace",
    }
    return replacements.get(s, s)


def make_fig_3_1_architecture(out_dir: Path, stats: dict) -> None:
    """Conceptual 3-row vertical clean-room pipeline schematic."""
    n_terms = int(stats["n_terms"])
    gamma_val = float(stats.get("gamma", 0.85))
    fig, ax = plt.subplots(figsize=(6.0, 5.15), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, fc, ec, title_color="#0F172A",
                 lw=1.2, title_fs=9.3, body_fs=8.6, line_step=None, hdr_h=4.9):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle="-"
        )
        ax.add_patch(rect)
        hdr_y = y + h - hdr_h
        ax.plot([x + 0.5, x + w - 0.5], [hdr_y, hdr_y], color=ec, lw=0.65, alpha=0.45)
        ax.text(x + w / 2, y + h - hdr_h / 2 - 0.15, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color)

        body_top = hdr_y
        body_bot = y
        n_lines = len(lines)
        step = (body_top - body_bot) / (n_lines + 0.75) if line_step is None else line_step
        center_y = (body_top + body_bot) / 2.0
        start_y = center_y + step * (n_lines - 1) / 2.0
        for idx, text_line in enumerate(lines):
            ax.text(x + w / 2, start_y - idx * step, text_line,
                    ha="center", va="center", fontsize=body_fs, color="#0F172A")

    def arrow(x1, y1, x2, y2, color="#1E293B", lw=1.25):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=10.5)
        )

    ax.text(50, 97.6, f"Controlled DeepGOPlus-CAFA5 Pipeline ($C = {n_terms:,}$ Target GO Terms)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")

    draw_box(
        1.2, 75.5, 38.0, 17.5, "Sequence Input",
        [
            "One-hot matrix $X \\in \\{0, 1\\}^{2000 \\times 21}$",
            "Ch. 1–20: 20 standard amino acids",
            "Ch. 0: unknown residues & padding",
        ],
        fc="#F8FAFC", ec="#0F766E", title_color="#0F766E", body_fs=8.3, line_step=3.7
    )
    draw_box(
        45.2, 75.5, 45.8, 17.5, "Fixed DeepGOPlus 1D-CNN",
        [
            "16 parallel Conv1D ($k = 8, 16, \\ldots, 128$)",
            "512 filters each + Global MaxPool",
            "Protein vector $h(s) \\in \\mathbb{R}^{8192}$",
        ],
        fc="#EFF6FF", ec="#1E3A8A", title_color="#1E3A8A", body_fs=8.5, line_step=3.7
    )
    arrow(39.7, 84.2, 44.7, 84.2, color="#1E293B")

    draw_box(
        1.2, 51.3, 38.0, 19.8, "GO Knowledge Sources",
        [
            "1. Strict GO DAG (is_a + part_of)",
            "2. GO textual definitions",
            "3. 90% train co-annotations",
            "4. Random $\\mathcal{N}(0, \\sigma_{\\mathrm{anc}}^2)$ control",
        ],
        fc="#FFFBEB", ec="#B45309", title_color="#92400E", body_fs=8.3, line_step=3.5, hdr_h=5.2
    )
    draw_box(
        45.2, 51.3, 45.8, 19.8, f"200-d GO Embeddings ($E \\in \\mathbb{{R}}^{{{n_terms} \\times 200}}$)",
        [
            "Anc2Vec (strict 2-relation structural)",
            "PubMedBERT Text + PCA (200-d)",
            "PPMI-SVD Co-occurrence ($U\\Sigma^{0.5}$, 90% train)",
            "Random Gaussian control (matched scale)",
        ],
        fc="#F8FAFC", ec="#475569", title_color="#1E293B", title_fs=9.0, body_fs=8.2, line_step=3.5, hdr_h=5.2
    )
    arrow(39.7, 61.2, 44.7, 61.2, color="#1E293B")

    draw_box(
        6.5, 26.2, 84.5, 18.2, "Head A: Factorized Subspace Head (Rank-200 Bottleneck)",
        [
            "$p(s) = P^{\\top} h(s) \\in \\mathbb{R}^{200}, \\quad \\hat{y}_i = \\sigma(p(s)^{\\top} e_i + b_i)$",
            f"$W_{{\\mathrm{{eff}}}} = E P^{{\\top}}, \\quad \\mathrm{{rank}}(W_{{\\mathrm{{eff}}}}) \\leq 200 \\ll {n_terms:,}$",
            "Architectural rank cap degrades frequent-term precision on MF and BP",
        ],
        fc="#FEF2F2", ec="#B91C1C", title_color="#991B1B", lw=1.2, body_fs=8.7, line_step=4.05
    )

    draw_box(
        6.5, 1.2, 84.5, 21.4, f"Head B: Semantic Graph Laplacian Head ($\\gamma = {gamma_val:.2f}$, Root-Masked)",
        [
            f"Full-rank $W \\in \\mathbb{{R}}^{{{n_terms} \\times 8192}}$ + 90%-train prior-logit bias $b^{{(0)}}$",
            "Train loss: $\\mathcal{L}_{\\mathrm{BCE}} + [\\lambda_{\\mathrm{lap}} / (C d_{\\mathrm{in}})] \\sum_{i} \\omega_i \\Vert W_i - (S_{16}(E)W)_i \\Vert_2^2$",
            "Inference (training = False): standard dense $\\sigma(W h(s) + b)$",
            "Zero inference overhead; preserves frequent capacity + rare-term transfer",
        ],
        fc="#ECFDF5", ec="#065F46", title_color="#065F46", lw=1.65, body_fs=8.5, line_step=3.95
    )

    bus_h_x = 96.2
    ax.plot([91.4, bus_h_x, bus_h_x], [84.2, 84.2, 11.9], color="#1E3A8A", lw=1.35)
    arrow(bus_h_x, 35.3, 91.5, 35.3, color="#1E3A8A", lw=1.35)
    arrow(bus_h_x, 11.9, 91.5, 11.9, color="#1E3A8A", lw=1.35)
    ax.text(97.7, 62.5, "$h(s)$", ha="center", va="center", rotation=90,
            fontsize=8.8, fontweight="bold", color="#1E3A8A")

    bus_e_x = 2.6
    channel_y = 47.9
    ax.plot([68.1, 68.1, bus_e_x, bus_e_x], [50.9, channel_y, channel_y, 11.9],
            color="#475569", lw=1.35)
    arrow(bus_e_x, 35.3, 6.0, 35.3, color="#475569", lw=1.35)
    arrow(bus_e_x, 11.9, 6.0, 11.9, color="#475569", lw=1.35)
    ax.text(1.3, 24.0, "$E$", ha="center", va="center", rotation=90,
            fontsize=8.8, fontweight="bold", color="#475569")

    fig.tight_layout(pad=0.1)
    fig.savefig(out_dir / "fig_3_1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_3_2_adaptive_weights(out_dir: Path, stats: dict) -> None:
    """Plot global frequency-adaptive weight curve strictly from `--train-stats-json`."""
    med_count = float(stats["train_part_term_count_median"])
    min_count = int(stats["train_part_term_count_min"])
    max_count = int(stats["train_part_term_count_max"])
    rare_cutoff = int(stats.get("rare_threshold", 100))
    gamma = float(stats.get("gamma", 0.85))

    x_lo = max(1.0, min_count * 0.5)
    x_hi = max(max_count * 1.4, rare_cutoff * 2.0)
    n = np.logspace(np.log10(x_lo), np.log10(x_hi), 600)
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=300)

    m = med_count + 5.0
    w = (m / (n + m)) ** gamma

    if min_count < rare_cutoff:
        ax.axvspan(min_count, rare_cutoff, color="#F1F5F9", alpha=0.95, zorder=0,
                   label=f"Rare GO regime (${min_count} \\leq n_i < {rare_cutoff}$)")
    ax.axvline(min_count, color="#64748B", linestyle="--", linewidth=0.95, zorder=2)
    ax.axvline(rare_cutoff, color="#334155", linestyle=":", linewidth=1.15, zorder=2)

    ax.plot(n, w, color="#1E3A8A", linestyle="-", linewidth=2.1, zorder=3,
            label=f"Global schedule ($m = \\mathrm{{median}}(\\mathbf{{n}})+5 = {m:.1f}$)")

    pts_n = np.array([min_count, med_count, max_count], dtype=np.float64)
    pts_w = (m / (pts_n + m)) ** gamma
    ax.scatter(pts_n, pts_w, color="#0F172A", s=28, zorder=4)

    ax.annotate(f"Min kept term\n($n_i = {min_count},\\; \\tilde{{\\omega}}_i = {pts_w[0]:.3f}$)",
                xy=(pts_n[0], pts_w[0]), xytext=(max(pts_n[0] * 2.2, rare_cutoff * 1.15), 0.14),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
                fontsize=8.2, color="#0F172A", zorder=5,
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.95, pad=2.2))

    ax.annotate(f"Global median\n($n_i = {med_count:.0f},\\; \\tilde{{\\omega}}_i = {pts_w[1]:.3f}$)",
                xy=(pts_n[1], pts_w[1]), xytext=(pts_n[1] * 2.4, min(0.85, pts_w[1] + 0.08)),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
                fontsize=8.2, color="#0F172A", zorder=5,
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.95, pad=2.2))

    ax.annotate(f"Max kept term ($n_i = {max_count:,}$):\n$\\tilde{{\\omega}}_i = {pts_w[2]:.5f}$",
                xy=(pts_n[2], pts_w[2]), xytext=(max(pts_n[1] * 4.0, pts_n[2] * 0.03), 0.25),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
                fontsize=8.2, color="#0F172A", zorder=5,
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.95, pad=2.2))

    ax.set_xscale("log")
    ax.set_xlabel("90% Training-Split Annotation Count $n_i$ (log scale)", fontsize=9.5)
    ax.set_ylabel(f"Unnormalized Weight $\\tilde{{\\omega}}_i = (m / (n_i + m))^{{{gamma:.2f}}}$", fontsize=9.5)
    ax.set_title(f"Global Frequency-Adaptive Laplacian Weighting ($m = {m:.1f}, \\gamma = {gamma:.2f}$)",
                 fontsize=10.0, fontweight="bold", pad=8)
    ax.tick_params(labelsize=8.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(x_lo, x_hi)
    ax.legend(frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.4, loc="upper right")

    fig.tight_layout(pad=0.3)
    fig.savefig(out_dir / "fig_3_2_adaptive_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_5_1_cnn_fmax_recovery(out_dir: Path, comp_df: pd.DataFrame) -> None:
    """CNN-only CAFA5 Fmax chart loaded dynamically from `--comparison-csv`."""
    cnn_rows = [idx for idx in comp_df.index if "cnn-only" in idx.lower()]
    if not cnn_rows:
        raise ValueError(f"No CNN-only rows found in comparison table (rows={list(comp_df.index)})")

    models = [short_model_label(r) for r in cnn_rows]
    mf = comp_df.loc[cnn_rows, "MF_Fmax"].astype(float).to_numpy()
    bp = comp_df.loc[cnn_rows, "BP_Fmax"].astype(float).to_numpy()
    cc = comp_df.loc[cnn_rows, "CC_Fmax"].astype(float).to_numpy()

    x = np.arange(len(models))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.0, 3.95), dpi=300)
    ax.bar(x - w, mf, width=w, label="MF $F_{\\max}$", color=C_MF,
           edgecolor="#0F172A", linewidth=0.55)
    ax.bar(x, bp, width=w, label="BP $F_{\\max}$", color=C_BP,
           edgecolor="#0F172A", linewidth=0.55, hatch="///")
    ax.bar(x + w, cc, width=w, label="CC $F_{\\max}$", color=C_CC,
           edgecolor="#0F172A", linewidth=0.55, hatch="...")

    y_min = max(0.0, float(np.nanmin(np.concatenate([mf, bp, cc]))) - 0.06)
    y_max = min(1.05, float(np.nanmax(np.concatenate([mf, bp, cc]))) + 0.08)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.3, rotation=32, ha="right")
    ax.set_ylabel("Protein-Centric $F_{\\max}$ (CNN-Only)", fontsize=9.5)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylim(y_min, max(y_max, y_min + 0.15))
    ax.set_title("CNN-Only CAFA5 $F_{\\max}$ Across Clean-Room Output Heads",
                 fontsize=10.0, fontweight="bold", pad=26)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.135),
              frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_dir / "fig_5_1_cnn_fmax_recovery.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_5_2_hybrid_comparison(out_dir: Path, comp_df: pd.DataFrame) -> None:
    """Stacked 2x1 Hybrid (CNN + DIAMOND) chart loaded dynamically from `--comparison-csv`."""
    hyb_rows = [
        idx for idx in comp_df.index
        if "diamond-only" in idx.lower() or "hybrid" in idx.lower()
    ]
    if not hyb_rows:
        hyb_rows = list(comp_df.index)

    models = [short_model_label(r) for r in hyb_rows]
    mf_f = comp_df.loc[hyb_rows, "MF_Fmax"].astype(float).to_numpy()
    bp_f = comp_df.loc[hyb_rows, "BP_Fmax"].astype(float).to_numpy()
    cc_f = comp_df.loc[hyb_rows, "CC_Fmax"].astype(float).to_numpy()

    mf_a = comp_df.loc[hyb_rows, "MF_AUPR"].astype(float).to_numpy()
    bp_a = comp_df.loc[hyb_rows, "BP_AUPR"].astype(float).to_numpy()
    cc_a = comp_df.loc[hyb_rows, "CC_AUPR"].astype(float).to_numpy()

    x = np.arange(len(models))
    w = 0.26
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.3), dpi=300, sharex=True)

    b1 = ax1.bar(x - w, mf_f, w, label="MF", color=C_MF, edgecolor="#0F172A", linewidth=0.55)
    b2 = ax1.bar(x, bp_f, w, label="BP", color=C_BP, edgecolor="#0F172A", linewidth=0.55, hatch="///")
    b3 = ax1.bar(x + w, cc_f, w, label="CC", color=C_CC, edgecolor="#0F172A", linewidth=0.55, hatch="...")
    f_vals = np.concatenate([mf_f, bp_f, cc_f])
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.set_ylabel("Hybrid $F_{\\max}$", fontsize=9.5)
    ax1.set_ylim(max(0.0, float(np.nanmin(f_vals)) - 0.05), min(1.05, float(np.nanmax(f_vals)) + 0.07))
    ax1.set_title("(a) Hybrid Protein-Centric $F_{\\max}$", fontsize=9.5, fontweight="bold", pad=5)

    ax2.bar(x - w, mf_a, w, color=C_MF, edgecolor="#0F172A", linewidth=0.55)
    ax2.bar(x, bp_a, w, color=C_BP, edgecolor="#0F172A", linewidth=0.55, hatch="///")
    ax2.bar(x + w, cc_a, w, color=C_CC, edgecolor="#0F172A", linewidth=0.55, hatch="...")
    a_vals = np.concatenate([mf_a, bp_a, cc_a])
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8.4, rotation=32, ha="right")
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.set_ylabel("Hybrid Anchored AUPR", fontsize=9.5)
    ax2.set_ylim(max(0.0, float(np.nanmin(a_vals)) - 0.05), min(1.05, float(np.nanmax(a_vals)) + 0.07))
    ax2.set_title("(b) Hybrid Protein-Centric Anchored AUPR", fontsize=9.5, fontweight="bold", pad=5)

    fig.legend([b1, b2, b3], ["MF", "BP", "CC"], ncol=3, loc="upper center",
               bbox_to_anchor=(0.52, 0.948), frameon=True, facecolor="white",
               edgecolor="#94A3B8", fontsize=8.8)
    fig.suptitle("Hybrid (CNN + 90%-Train DIAMOND) Performance vs. Homology Baseline",
                 fontsize=10.2, fontweight="bold", y=0.992)
    fig.tight_layout(rect=(0, 0, 1, 0.905), h_pad=0.9)
    fig.savefig(out_dir / "fig_5_2_hybrid_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _style_for_model(label: str):
    low = label.lower()
    if "random" in low or "shuffled" in low:
        return (C_RAND, "xxx")
    if "subspace" in low:
        return (C_COOC_S if "cooc" in low else C_SUB, "///")
    if "semlap" in low or "lap" in low:
        if "text" in low:
            return (C_TXT, "")
        if "cooc" in low:
            return (C_COOC, "")
        return (C_ANC, "")
    if "prior" in low:
        return (C_PRIOR, "")
    return (C_BASE, "")


def make_fig_5_3_macro_vs_rare_auroc(out_dir: Path, auc_df: pd.DataFrame, stats: dict) -> None:
    """Macro vs. Rare-term AUROC loaded dynamically from `--class-auc-csv` & `--train-stats-json`."""
    all_col = next(c for c in auc_df.columns if c.startswith("Class_AUC_All"))
    rare_col = next(c for c in auc_df.columns if c.startswith("Rare_lt") and "AUC" in c and not c.startswith("Prop_"))

    m_all = re.search(r"\((\d+)\)", all_col)
    n_all = int(m_all.group(1)) if m_all else int(stats.get("n_eval_test_terms", 0))
    m_rare = re.search(r"\((\d+)\)", rare_col)
    n_rare = int(m_rare.group(1)) if m_rare else int(stats.get("n_eval_rare_lt100_terms", 0))
    rare_cut = int(stats.get("rare_threshold", 100))

    labels = [short_model_label(str(m)) for m in auc_df["Model"].tolist()]
    macro = auc_df[all_col].astype(float).to_numpy()
    rare = auc_df[rare_col].astype(float).to_numpy()

    styles = [_style_for_model(lb) for lb in labels]
    colors = [s[0] for s in styles]
    hatches = [s[1] for s in styles]

    y = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 4.7), dpi=300, sharey=True)

    bars1 = ax1.barh(y, macro, color=colors, edgecolor="#0F172A", linewidth=0.55, height=0.66, zorder=2)
    for bar, h in zip(bars1, hatches):
        if h:
            bar.set_hatch(h)
    lo1 = max(0.0, float(np.nanmin(macro)) - 0.06)
    hi1 = min(1.05, float(np.nanmax(macro)) + 0.09)
    ax1.set_xlim(lo1, max(hi1, lo1 + 0.15))
    ax1.xaxis.set_major_locator(MultipleLocator(0.10))
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.tick_params(axis="x", labelsize=8.2)
    ax1.set_xlabel(f"Macro AUROC ({n_all:,} Non-Root Terms)", fontsize=9.0)
    ax1.set_title("(a) Overall Class Macro AUROC", fontsize=9.2, fontweight="bold", pad=6)
    best_m = float(np.nanmax(macro))
    for bar, v in zip(bars1, macro):
        if np.isfinite(v):
            ax1.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                     va="center", fontsize=7.8,
                     fontweight="bold" if abs(v - best_m) < 1e-6 else "normal",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.96, pad=0.9), zorder=5)

    bars2 = ax2.barh(y, rare, color=colors, edgecolor="#0F172A", linewidth=0.55, height=0.66, zorder=2)
    for bar, h in zip(bars2, hatches):
        if h:
            bar.set_hatch(h)
    finite_rare = rare[np.isfinite(rare)]
    lo2 = max(0.0, (float(np.min(finite_rare)) - 0.06) if len(finite_rare) else 0.4)
    hi2 = min(1.05, (float(np.max(finite_rare)) + 0.10) if len(finite_rare) else 0.9)
    ax2.set_xlim(lo2, max(hi2, lo2 + 0.15))
    ax2.xaxis.set_major_locator(MultipleLocator(0.10))
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.tick_params(axis="x", labelsize=8.2)
    ax2.set_xlabel(f"Macro AUROC ({n_rare} Rare, $n_i < {rare_cut}$)", fontsize=9.0)
    ax2.set_title(f"(b) Rare-Term AUROC ($n_i < {rare_cut}$ in 90% Train)", fontsize=9.2, fontweight="bold", pad=6)
    best_r = float(np.max(finite_rare)) if len(finite_rare) else -1.0
    for bar, v in zip(bars2, rare):
        if np.isfinite(v):
            ax2.text(v + 0.006, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                     va="center", fontsize=7.8,
                     fontweight="bold" if abs(v - best_r) < 1e-6 else "normal",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.96, pad=0.9), zorder=5)

    legend_handles = [
        patches.Patch(facecolor=C_PRIOR, edgecolor="#0F172A", label="Dense Baselines"),
        patches.Patch(facecolor=C_SUB, edgecolor="#0F172A", hatch="///", label="Subspace (rank $\\leq$ 200)"),
        patches.Patch(facecolor=C_RAND, edgecolor="#0F172A", hatch="xxx", label="Random / Shuffled Controls"),
        patches.Patch(facecolor=C_ANC, edgecolor="#0F172A", label="Semantic SemLap"),
    ]
    fig.legend(handles=legend_handles, ncol=2, loc="upper center", bbox_to_anchor=(0.56, 0.945),
               frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.3,
               columnspacing=1.5, handlelength=1.6)
    fig.suptitle("Class-Centric Evaluation: Root-Excluded Macro & 90%-Train Rare-Term AUROC",
                 fontsize=10.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=(0, 0, 1, 0.855), w_pad=0.65)
    fig.savefig(out_dir / "fig_5_3_macro_vs_rare_auroc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comparison-csv", type=Path,
                    default=repo_root / "results_cafa5" / "comparison.csv")
    ap.add_argument("--class-auc-csv", type=Path,
                    default=repo_root / "results_cafa5" / "class_auc_comparison.csv")
    ap.add_argument("--train-stats-json", type=Path,
                    default=repo_root / "data" / "clean_data_stats.json")
    ap.add_argument("--out-dir", type=Path,
                    default=script_dir / "figures")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    for label, p in [("--comparison-csv", args.comparison_csv),
                     ("--class-auc-csv", args.class_auc_csv),
                     ("--train-stats-json", args.train_stats_json)]:
        if not p.is_file():
            raise FileNotFoundError(f"Required input artifact for {label} not found: {p}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.train_stats_json, "r", encoding="utf-8") as fp:
        stats = json.load(fp)
    comp_df = load_comparison_table(args.comparison_csv)
    auc_df = pd.read_csv(args.class_auc_csv)

    make_fig_3_1_architecture(args.out_dir, stats)
    make_fig_3_2_adaptive_weights(args.out_dir, stats)
    make_fig_5_1_cnn_fmax_recovery(args.out_dir, comp_df)
    make_fig_5_2_hybrid_comparison(args.out_dir, comp_df)
    make_fig_5_3_macro_vs_rare_auroc(args.out_dir, auc_df, stats)
    print(f"[OK] Dynamically generated 5 print-ready thesis figures in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
