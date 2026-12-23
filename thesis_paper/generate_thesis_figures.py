#!/usr/bin/env python3
"""
Generate 5 publication-ready (300 DPI, 6.0-inch width) academic figures for
Luu Minh Chu's DeepGOPlus-CAFA5 Capstone Thesis.

Design choices:
  * Width fixed natively at 6.0 in (<= UIT 6.10 in usable A4 text width) so
    figures never bleed past the right margin and fonts print at full scale.
  * Dual-safe palette: muted colorblind-safe hues combined with strong luminance
    contrast and distinct hatch/line patterns so every chart looks sharp on
    color-printed figure pages AND stays 100% legible in B&W photocopies.
  * Print-readable typography (>= 8.0-9.5 pt across boxes, labels, and legends)
    with explicit per-line vertical spacing in Figure 3.1 to prevent math overlaps.

Usage:
    pip install matplotlib numpy
    python generate_thesis_figures.py

Outputs (saved in ./figures/):
    figures/fig_3_1_architecture.png
    figures/fig_3_2_adaptive_weights.png
    figures/fig_5_1_cnn_fmax_recovery.png
    figures/fig_5_2_hybrid_comparison.png
    figures/fig_5_3_macro_vs_rare_auroc.png
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import FormatStrFormatter

OUT_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact empirical CAFA5 training-split statistics across all 6,748 target GO terms
# (N_train = 128,021 proteins; min = 41, median = 134.0, max = 83,640 -> m = 139.0).
CAFA5_GLOBAL_MEDIAN = 134.0
CAFA5_MIN_COUNT = 41
CAFA5_MAX_COUNT = 83640

# Dual-safe academic palette (distinct in BOTH color print and grayscale)
C_MF = "#1E3A8A"       # Deep navy (dark luminance) + solid
C_BP = "#0F766E"       # Muted teal (mid luminance) + ///
C_CC = "#EAB308"       # Warm ochre/gold (light luminance) + ...
C_BASE = "#334155"     # Charcoal slate
C_PRIOR = "#1D4ED8"    # Cobalt blue
C_SUB = "#CBD5E1"      # Light cool gray (subspace)
C_COOC_S = "#F59E0B"   # Amber (cooc subspace)
C_RAND = "#E11D48"     # Muted crimson (random controls)
C_ANC = "#065F46"      # Deep forest emerald (Anc2Vec SemLap50)
C_TXT = "#0284C7"      # Steel blue (Text SemLap50)
C_COOC = "#0D9488"     # Teal (Cooc SemLap50)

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


def make_fig_3_1_architecture() -> None:
    """Redesigned 3-row vertical pipeline diagram (6.0 x 5.15 in):
    consistent solid borders, 8.3-9.4 pt readable text, explicit per-line
    y-coordinates (zero math collision), standardized lambda_lap symbol,
    accurate channel-0 padding label, and non-crossing orthogonal buses."""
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
        if line_step is None:
            avail = body_top - body_bot
            step = avail / (n_lines + 0.75)
        else:
            step = line_step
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

    # Overall title
    ax.text(50, 97.6, "Controlled DeepGOPlus-CAFA5 Pipeline ($C = 6{,}748$ Target GO Terms)",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")

    # Row 1 (Top): Sequence Input -> Fixed DeepGOPlus 1D-CNN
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

    # Row 2 (Middle): GO Knowledge Sources -> 200-d GO Embeddings E
    draw_box(
        1.2, 51.3, 38.0, 19.8, "GO Knowledge Sources",
        [
            "1. GO DAG ancestry (5 basic relations)",
            "2. GO textual definitions",
            "3. 90% train co-annotations",
            "4. Random $\\mathcal{N}(0, \\sigma_{\\mathrm{anc}}^2)$ control",
        ],
        fc="#FFFBEB", ec="#B45309", title_color="#92400E", body_fs=8.3, line_step=3.5, hdr_h=5.2
    )
    draw_box(
        45.2, 51.3, 45.8, 19.8, "200-d GO Embeddings ($E \\in \\mathbb{R}^{6748 \\times 200}$)",
        [
            "Anc2Vec (3-head structural encoder)",
            "PubMedBERT Text + PCA (93.7% var.)",
            "PPMI-SVD Co-occurrence ($U\\Sigma^{0.5}$, 83.2%)",
            "Random Gaussian control (matched scale)",
        ],
        fc="#F8FAFC", ec="#475569", title_color="#1E293B", title_fs=9.0, body_fs=8.2, line_step=3.5, hdr_h=5.2
    )
    arrow(39.7, 61.2, 44.7, 61.2, color="#1E293B")

    # Row 3a: Head A — Factorized Subspace Head
    draw_box(
        6.5, 26.2, 84.5, 18.2, "Head A: Factorized Subspace Head (Rank-200 Bottleneck)",
        [
            "$p(s) = P^{\\top} h(s) \\in \\mathbb{R}^{200}, \\quad \\hat{y}_i = \\sigma(p(s)^{\\top} e_i + b_i)$",
            "$W_{\\mathrm{eff}} = E P^{\\top}, \\quad \\mathrm{rank}(W_{\\mathrm{eff}}) \\leq 200 \\ll 6{,}748$",
            "Architectural rank cap degrades frequent-term precision on MF and BP",
        ],
        fc="#FEF2F2", ec="#B91C1C", title_color="#991B1B", lw=1.2, body_fs=8.7, line_step=4.05
    )

    # Row 3b: Head B — Semantic Graph Laplacian Head (SemLap50)
    draw_box(
        6.5, 1.2, 84.5, 21.4, "Head B: Semantic Graph Laplacian Head (SemLap50)",
        [
            "Full-rank $W \\in \\mathbb{R}^{6748 \\times 8192}$ + training prior-logit bias $b^{(0)}$",
            "Train loss: $\\mathcal{L}_{\\mathrm{BCE}} + [\\lambda_{\\mathrm{lap}} / (C d_{\\mathrm{in}})] \\sum_{i} \\omega_i \\Vert W_i - (S_{16}(E)W)_i \\Vert_2^2$",
            "Inference (training = False): standard dense $\\sigma(W h(s) + b)$",
            "Zero inference overhead; preserves frequent capacity + rare-term transfer",
        ],
        fc="#ECFDF5", ec="#065F46", title_color="#065F46", lw=1.65, body_fs=8.5, line_step=3.95
    )

    # Non-crossing orthogonal bus 1 (Right gutter): h(s) from 1D-CNN -> Head A & Head B
    bus_h_x = 96.2
    ax.plot([91.4, bus_h_x, bus_h_x], [84.2, 84.2, 11.9], color="#1E3A8A", lw=1.35)
    arrow(bus_h_x, 35.3, 91.5, 35.3, color="#1E3A8A", lw=1.35)
    arrow(bus_h_x, 11.9, 91.5, 11.9, color="#1E3A8A", lw=1.35)
    ax.text(97.7, 62.5, "$h(s)$", ha="center", va="center", rotation=90,
            fontsize=8.8, fontweight="bold", color="#1E3A8A")

    # Non-crossing orthogonal bus 2 (Left gutter): E from Row 2 Right -> Head A & Head B
    bus_e_x = 2.6
    channel_y = 47.9
    ax.plot([68.1, 68.1, bus_e_x, bus_e_x], [50.9, channel_y, channel_y, 11.9],
            color="#475569", lw=1.35)
    arrow(bus_e_x, 35.3, 6.0, 35.3, color="#475569", lw=1.35)
    arrow(bus_e_x, 11.9, 6.0, 11.9, color="#475569", lw=1.35)
    ax.text(1.3, 24.0, "$E$", ha="center", va="center", rotation=90,
            fontsize=8.8, fontweight="bold", color="#475569")

    fig.tight_layout(pad=0.1)
    fig.savefig(OUT_DIR / "fig_3_1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_3_2_adaptive_weights() -> None:
    """Plot the exact global frequency-adaptive weight curve with bold vector n,
    scalar n_i callouts, and three-significant-digit endpoint values."""
    n = np.logspace(np.log10(20), np.log10(1.2e5), 600)
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=300)

    m = CAFA5_GLOBAL_MEDIAN + 5.0  # exact m = 139.0
    w = (m / (n + m)) ** 0.85

    ax.axvspan(CAFA5_MIN_COUNT, 100, color="#F1F5F9", alpha=0.95, zorder=0,
               label="Rare GO regime ($41 \\leq n_i < 100$)")
    ax.axvline(CAFA5_MIN_COUNT, color="#64748B", linestyle="--", linewidth=0.95, zorder=2)
    ax.axvline(100, color="#334155", linestyle=":", linewidth=1.15, zorder=2)

    ax.plot(n, w, color="#1E3A8A", linestyle="-", linewidth=2.1, zorder=3,
            label="Global schedule ($m = \\mathrm{median}(\\mathbf{n})+5 = 139.0$)")

    pts_n = [CAFA5_MIN_COUNT, CAFA5_GLOBAL_MEDIAN, CAFA5_MAX_COUNT]
    pts_w = [(m / (v + m)) ** 0.85 for v in pts_n]
    ax.scatter(pts_n, pts_w, color="#0F172A", s=28, zorder=4)

    # Placed cleanly outside the shaded rare zone (clear of both n_i=41 and n_i=100 lines)
    ax.annotate("Min kept term\n($n_i = 41,\\; \\tilde{\\omega}_i = 0.803$)",
                xy=(CAFA5_MIN_COUNT, pts_w[0]), xytext=(135, 0.14),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
                fontsize=8.2, color="#0F172A", zorder=5,
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.95, pad=2.2))

    ax.annotate("Global median\n($n_i = 134,\\; \\tilde{\\omega}_i = 0.563$)",
                xy=(CAFA5_GLOBAL_MEDIAN, pts_w[1]), xytext=(360, 0.62),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
                fontsize=8.2, color="#0F172A", zorder=5,
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.95, pad=2.2))

    ax.annotate("Max kept term ($n_i = 83{,}640$):\n$\\tilde{\\omega}_i = 0.00433$ (near-zero penalty,\nfits freely at full rank)",
                xy=(CAFA5_MAX_COUNT, pts_w[2]), xytext=(2300, 0.25),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
                fontsize=8.2, color="#0F172A", zorder=5,
                bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.95, pad=2.2))

    ax.set_xscale("log")
    ax.set_xlabel("CAFA5 Training-Set Annotation Count $n_i$ (log scale)", fontsize=9.5)
    ax.set_ylabel("Unnormalized Weight $\\tilde{\\omega}_i = (m / (n_i + m))^{0.85}$", fontsize=9.5)
    ax.set_title("Global Frequency-Adaptive Laplacian Weighting on CAFA5 ($m = 139.0, \\gamma = 0.85$)",
                 fontsize=10.0, fontweight="bold", pad=8)
    ax.tick_params(labelsize=8.5)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(20, 1.2e5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.4, loc="upper right")

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig_3_2_adaptive_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_5_1_cnn_fmax_recovery() -> None:
    """CNN-only CAFA5 Fmax chart with rotated 8.3 pt x-labels and standardized baseline naming."""
    models = [
        "Dense (Baseline)",
        "Dense+Prior",
        "Random Subspace",
        "Anc2Vec Subspace",
        "Text Subspace",
        "Cooc Subspace",
        "Random SemLap50",
        "Anc2Vec SemLap50",
        "Text SemLap50",
        "Cooc SemLap50",
    ]
    mf = [0.433, 0.425, 0.310, 0.339, 0.341, 0.389, 0.396, 0.406, 0.397, 0.397]
    bp = [0.329, 0.341, 0.285, 0.308, 0.306, 0.316, 0.337, 0.338, 0.339, 0.340]
    cc = [0.618, 0.622, 0.607, 0.585, 0.607, 0.620, 0.625, 0.625, 0.621, 0.618]

    x = np.arange(len(models))
    w = 0.26

    fig, ax = plt.subplots(figsize=(6.0, 3.95), dpi=300)
    ax.bar(x - w, mf, width=w, label="MF $F_{\\max}$", color=C_MF,
           edgecolor="#0F172A", linewidth=0.55)
    ax.bar(x, bp, width=w, label="BP $F_{\\max}$", color=C_BP,
           edgecolor="#0F172A", linewidth=0.55, hatch="///")
    ax.bar(x + w, cc, width=w, label="CC $F_{\\max}$", color=C_CC,
           edgecolor="#0F172A", linewidth=0.55, hatch="...")

    ax.axvline(1.5, color="#475569", linestyle="--", linewidth=0.9)
    ax.axvline(5.5, color="#475569", linestyle="--", linewidth=0.9)
    ax.text(0.5, 0.665, "Baselines", ha="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax.text(3.5, 0.665, "Rank-200 Subspace", ha="center", fontsize=8.5, fontweight="bold", color="#991B1B")
    ax.text(7.5, 0.665, "SemLap50 Full-Rank", ha="center", fontsize=8.5, fontweight="bold", color="#065F46")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.3, rotation=32, ha="right")
    ax.set_ylabel("Protein-Centric $F_{\\max}$ (CNN-Only)", fontsize=9.5)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", labelsize=8.5)
    ax.set_ylim(0.22, 0.70)
    ax.set_title("CNN-Only CAFA5 $F_{\\max}$: Subspace Degradation vs. SemLap50 Recovery",
                 fontsize=10.0, fontweight="bold", pad=26)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.135),
              frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig_5_1_cnn_fmax_recovery.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_5_2_hybrid_comparison() -> None:
    """Stacked 2x1 Hybrid (CNN + DIAMOND) chart covering all 11 primary models
    at full 6.0-in width with labeled group dividers in panel (a)."""
    models = [
        "DIAMOND-Only",
        "Dense (Baseline)",
        "Dense+Prior",
        "Random Subspace",
        "Anc2Vec Subspace",
        "Text Subspace",
        "Cooc Subspace",
        "Random SemLap50",
        "Anc2Vec SemLap50",
        "Text SemLap50",
        "Cooc SemLap50",
    ]
    mf_f = [0.619, 0.612, 0.598, 0.594, 0.610, 0.609, 0.615, 0.602, 0.596, 0.597, 0.600]
    bp_f = [0.379, 0.406, 0.401, 0.400, 0.389, 0.394, 0.403, 0.394, 0.401, 0.399, 0.402]
    cc_f = [0.628, 0.660, 0.657, 0.664, 0.650, 0.663, 0.661, 0.664, 0.667, 0.663, 0.660]

    mf_a = [0.490, 0.540, 0.523, 0.490, 0.535, 0.527, 0.545, 0.526, 0.519, 0.515, 0.521]
    bp_a = [0.245, 0.315, 0.312, 0.309, 0.303, 0.307, 0.310, 0.308, 0.309, 0.314, 0.311]
    cc_a = [0.492, 0.669, 0.674, 0.672, 0.657, 0.678, 0.670, 0.678, 0.674, 0.672, 0.677]

    x = np.arange(len(models))
    w = 0.26
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.3), dpi=300, sharex=True)

    b1 = ax1.bar(x - w, mf_f, w, label="MF", color=C_MF, edgecolor="#0F172A", linewidth=0.55)
    b2 = ax1.bar(x, bp_f, w, label="BP", color=C_BP, edgecolor="#0F172A", linewidth=0.55, hatch="///")
    b3 = ax1.bar(x + w, cc_f, w, label="CC", color=C_CC, edgecolor="#0F172A", linewidth=0.55, hatch="...")
    ax1.axvline(0.5, color="#475569", linestyle=":", linewidth=0.9)
    ax1.axvline(2.5, color="#475569", linestyle="--", linewidth=0.85)
    ax1.axvline(6.5, color="#475569", linestyle="--", linewidth=0.85)

    # Clear group headers aligned to the vertical dividers
    ax1.text(0.0, 0.692, "Homol.", ha="center", fontsize=7.8, fontweight="bold", color="#334155")
    ax1.text(1.5, 0.692, "Baselines", ha="center", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax1.text(4.5, 0.692, "Rank-200 Subspace", ha="center", fontsize=8.0, fontweight="bold", color="#991B1B")
    ax1.text(8.5, 0.692, "SemLap50 Full-Rank", ha="center", fontsize=8.0, fontweight="bold", color="#065F46")

    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.set_ylabel("Hybrid $F_{\\max}$", fontsize=9.5)
    ax1.set_ylim(0.34, 0.725)
    ax1.set_title("(a) Hybrid Protein-Centric $F_{\\max}$", fontsize=9.5, fontweight="bold", pad=5)

    ax2.bar(x - w, mf_a, w, color=C_MF, edgecolor="#0F172A", linewidth=0.55)
    ax2.bar(x, bp_a, w, color=C_BP, edgecolor="#0F172A", linewidth=0.55, hatch="///")
    ax2.bar(x + w, cc_a, w, color=C_CC, edgecolor="#0F172A", linewidth=0.55, hatch="...")
    ax2.axvline(0.5, color="#475569", linestyle=":", linewidth=0.9)
    ax2.axvline(2.5, color="#475569", linestyle="--", linewidth=0.85)
    ax2.axvline(6.5, color="#475569", linestyle="--", linewidth=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=8.4, rotation=32, ha="right")
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.set_ylabel("Hybrid AUPR", fontsize=9.5)
    ax2.set_ylim(0.20, 0.72)
    ax2.set_title("(b) Hybrid Protein-Centric AUPR", fontsize=9.5, fontweight="bold", pad=5)

    fig.legend([b1, b2, b3], ["MF", "BP", "CC"], ncol=3, loc="upper center",
               bbox_to_anchor=(0.52, 0.948), frameon=True, facecolor="white",
               edgecolor="#94A3B8", fontsize=8.8)
    fig.suptitle("Hybrid (CNN + DIAMOND) Performance vs. Homology-Only Baseline",
                 fontsize=10.2, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.905], h_pad=0.9)
    fig.savefig(OUT_DIR / "fig_5_2_hybrid_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_5_3_macro_vs_rare_auroc() -> None:
    """All-term macro AUROC vs. rare-term AUROC chart with larger 2x2 legend,
    8.5 pt model labels, opaque value labels, and wider x-limits."""
    labels = [
        "Dense (Baseline)",
        "Dense+Prior",
        "Random Subspace",
        "Anc2Vec Subspace",
        "Text Subspace",
        "Cooc Subspace",
        "Random SemLap50",
        "Anc2Vec SemLap50",
        "Text SemLap50",
        "Cooc SemLap50",
    ]
    macro = [0.7769, 0.7963, 0.6183, 0.7113, 0.7432, 0.7807, 0.7718, 0.7878, 0.7896, 0.7940]
    rare = [0.7873, 0.7974, 0.5395, 0.7405, 0.7684, 0.8081, 0.6567, 0.8122, 0.7946, 0.7809]
    colors = [
        C_BASE, C_PRIOR,
        "#FDA4AF", C_SUB, C_SUB, C_COOC_S,
        C_RAND, C_ANC, C_TXT, C_COOC,
    ]
    hatches = [
        "", "",
        "xxx", "///", "///", "///",
        "xxx", "", "", "",
    ]

    y = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.0, 4.7), dpi=300, sharey=True)

    for ax in (ax1, ax2):
        ax.axhline(1.5, color="#64748B", linestyle="--", linewidth=0.8, zorder=1)
        ax.axhline(5.5, color="#64748B", linestyle="--", linewidth=0.8, zorder=1)

    ax1.axvline(0.7963, color="#1D4ED8", linestyle=":", linewidth=1.1, zorder=1)
    bars1 = ax1.barh(y, macro, color=colors, edgecolor="#0F172A", linewidth=0.55, height=0.66, zorder=2)
    for bar, h in zip(bars1, hatches):
        if h:
            bar.set_hatch(h)
    ax1.set_xlim(0.55, 0.885)
    ax1.set_xticks([0.60, 0.70, 0.80])
    ax1.set_xticklabels(["0.60", "0.70", "0.80"])
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.tick_params(axis="x", labelsize=8.2)
    ax1.set_xlabel("Macro AUROC (1,148 Terms)", fontsize=9.0)
    ax1.set_title("(a) Overall Class Macro AUROC", fontsize=9.2, fontweight="bold", pad=6)
    for bar, v in zip(bars1, macro):
        ax1.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                 va="center", fontsize=7.8,
                 fontweight="bold" if v in (0.7963, 0.7940) else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.96, pad=0.9), zorder=5)

    ax2.axvline(0.7974, color="#1D4ED8", linestyle=":", linewidth=1.1, zorder=1)
    bars2 = ax2.barh(y, rare, color=colors, edgecolor="#0F172A", linewidth=0.55, height=0.66, zorder=2)
    for bar, h in zip(bars2, hatches):
        if h:
            bar.set_hatch(h)
    ax2.set_xlim(0.48, 0.915)
    ax2.set_xticks([0.50, 0.60, 0.70, 0.80])
    ax2.set_xticklabels(["0.50", "0.60", "0.70", "0.80"])
    ax2.tick_params(axis="x", labelsize=8.2)
    ax2.set_xlabel("Macro AUROC (27 Rare, $n_i < 100$)", fontsize=9.0)
    ax2.set_title("(b) Rare-Term AUROC (<100 Train)", fontsize=9.2, fontweight="bold", pad=6)
    for bar, v in zip(bars2, rare):
        ax2.text(v + 0.006, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                 va="center", fontsize=7.8,
                 fontweight="bold" if v in (0.8122, 0.6567) else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.96, pad=0.9), zorder=5)

    legend_handles = [
        patches.Patch(facecolor=C_PRIOR, edgecolor="#0F172A", label="Dense Baselines"),
        patches.Patch(facecolor=C_SUB, edgecolor="#0F172A", hatch="///", label="Subspace (rank $\\leq$ 200)"),
        patches.Patch(facecolor=C_RAND, edgecolor="#0F172A", hatch="xxx", label="Random Controls"),
        patches.Patch(facecolor=C_ANC, edgecolor="#0F172A", label="Semantic SemLap50"),
    ]
    fig.legend(handles=legend_handles, ncol=2, loc="upper center", bbox_to_anchor=(0.56, 0.945),
               frameon=True, facecolor="white", edgecolor="#94A3B8", fontsize=8.3,
               columnspacing=1.5, handlelength=1.6)
    fig.suptitle("Class-Centric Evaluation: Semantic Transfer & Rare-Term Ranking Reversal",
                 fontsize=10.0, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.855], w_pad=0.65)
    fig.savefig(OUT_DIR / "fig_5_3_macro_vs_rare_auroc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_3_1_architecture()
    make_fig_3_2_adaptive_weights()
    make_fig_5_1_cnn_fmax_recovery()
    make_fig_5_2_hybrid_comparison()
    make_fig_5_3_macro_vs_rare_auroc()
    print(f"[OK] Generated 5 print-ready (6.0-in, dual-safe) thesis figures in {OUT_DIR.resolve()}")