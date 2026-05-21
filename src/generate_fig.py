#!/usr/bin/env python3
"""
generate_report_figures.py

Generates all 6 figures needed for the LaTeX course report.

OUTPUT FILES (saved to outputs/report_figures/):
  trial_structure.png    — A→B→C trial diagram with ERP windows
  electrode_map.png      — Scalp map of electrode clusters
  accuracy_comparison.png — Bar chart: chance vs 2-feat vs 10-feat
  confusion_matrix.png   — Heatmap of aggregated confusion matrix
  grand_avg_erp.png      — Grand average ERP waveforms by condition
  feature_importance.png — Feature importance horizontal bar chart

REQUIRES:
  pip install matplotlib numpy pandas seaborn

INPUT FILES NEEDED (from your pipeline outputs):
  outputs/classification_extended/confusion_matrix.csv
  outputs/classification_extended/feature_coefficients.csv
  outputs/averaged_erp/grand_average_waveforms.csv

USAGE:
  python generate_report_figures.py

  # Override output directory
  python generate_report_figures.py --output-dir /your/path

  # Override input directories
  python generate_report_figures.py \
      --clf-dir  outputs/classification_extended \
      --erp-dir  outputs/averaged_erp
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── GLOBAL STYLE ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "savefig.pad_inches": 0.15,
})

# Colour palette consistent across all figures
C_BLUE   = "#185FA5"
C_TEAL   = "#1D9E75"
C_ORANGE = "#E67E22"
C_GRAY   = "#888780"
C_NAVY   = "#0D1B2A"
C_RED    = "#C0392B"
C_GREEN  = "#27AE60"
C_LIGHT  = "#F0F4F8"

COND_COLORS = {
    "WF_n400_cluster":  C_BLUE,
    "SEM_n400_cluster": C_TEAL,
    "SYN_n400_cluster": C_ORANGE,
    "WF_p600_cluster":  C_BLUE,
    "SEM_p600_cluster": C_TEAL,
    "SYN_p600_cluster": C_ORANGE,
}

LABEL_NAMES = {0: "well_formed", 1: "semantic_impl", 2: "syntactic_inv"}


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — TRIAL STRUCTURE DIAGRAM
# ══════════════════════════════════════════════════════════════════════════════
def fig_trial_structure(out_dir: Path) -> None:
    """
    Draws the A → B → C trial structure with the EEG response window
    and N400/P600 shaded regions on a timeline.
    """
    fig, axes = plt.subplots(
        2, 1, figsize=(8, 4.5),
        gridspec_kw={"height_ratios": [2.2, 1.3], "hspace": 0.55}
    )

    # ── TOP PANEL: three chunk boxes with arrows ────────────────────────────
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")

    chunks = [
        {"x": 0.3,  "label": "Chunk A",  "sub": "Context line\n(sets up the snippet)",
         "color": C_GRAY, "tag": "A"},
        {"x": 3.55, "label": "Chunk B",  "sub": "Continuation\n(builds structure)",
         "color": C_BLUE, "tag": "B"},
        {"x": 6.8,  "label": "Chunk C ★", "sub": "Critical token\n(anomaly or correct)",
         "color": C_TEAL, "tag": "C"},
    ]

    for ch in chunks:
        box = FancyBboxPatch(
            (ch["x"], 0.4), 2.7, 1.8,
            boxstyle="round,pad=0.08",
            linewidth=1.5,
            edgecolor=ch["color"],
            facecolor=ch["color"] + "22",
        )
        ax.add_patch(box)
        ax.text(ch["x"] + 1.35, 1.95, ch["label"],
                ha="center", va="center",
                fontsize=11, fontweight="bold", color=ch["color"])
        ax.text(ch["x"] + 1.35, 1.15, ch["sub"],
                ha="center", va="center",
                fontsize=8.5, color="#333333",
                linespacing=1.4)
        ax.text(ch["x"] + 1.35, 0.6, "1.305 s",
                ha="center", va="center",
                fontsize=8, color=C_GRAY)

    # arrows between boxes
    for x_start in [3.0, 6.25]:
        ax.annotate(
            "", xy=(x_start, 1.3), xytext=(x_start - 0.18, 1.3),
            arrowprops=dict(arrowstyle="-|>", color=C_GRAY,
                            lw=1.5, mutation_scale=14)
        )

    ax.set_title("Trial structure: each trial presents three code chunks in sequence",
                 fontsize=11, pad=6, color=C_NAVY)

    # ── BOTTOM PANEL: EEG timeline with shaded windows ─────────────────────
    ax2 = axes[1]
    ax2.set_xlim(-150, 850)
    ax2.set_ylim(-0.5, 2.5)
    ax2.axis("off")

    # Timeline line
    ax2.axhline(1.0, xmin=0.03, xmax=0.97,
                color=C_GRAY, linewidth=1.5, zorder=1)

    # C-event onset marker
    ax2.axvline(0, ymin=0.28, ymax=0.72,
                color=C_NAVY, linewidth=2, zorder=3)
    ax2.text(0, 0.1, "C-event\nonset (0 ms)",
             ha="center", va="top", fontsize=8.5, color=C_NAVY,
             fontweight="bold")

    # Baseline region
    ax2.axvspan(-100, 0, alpha=0.12, color=C_GRAY, zorder=2)
    ax2.text(-50, 1.85, "baseline\n−100–0 ms",
             ha="center", va="center", fontsize=8, color=C_GRAY)

    # N400 window
    ax2.axvspan(300, 500, alpha=0.25, color=C_BLUE, zorder=2)
    ax2.text(400, 1.85, "N400\n300–500 ms",
             ha="center", va="center", fontsize=9,
             color=C_BLUE, fontweight="bold")

    # P600 window
    ax2.axvspan(500, 800, alpha=0.2, color=C_ORANGE, zorder=2)
    ax2.text(650, 1.85, "P600\n500–800 ms",
             ha="center", va="center", fontsize=9,
             color=C_ORANGE, fontweight="bold")

    # Tick marks
    for ms, label in [(-100, "−100"), (0, "0"), (300, "300"),
                      (500, "500"), (800, "800 ms")]:
        ax2.plot([ms, ms], [0.85, 1.15], color=C_GRAY, lw=1.2, zorder=3)
        ax2.text(ms, 0.55, label, ha="center", va="top",
                 fontsize=8, color=C_GRAY)

    ax2.set_title("EEG response window: −100 ms to +800 ms from C-event onset  "
                  "(230 timepoints at 256 Hz)",
                  fontsize=9.5, color=C_NAVY, pad=4)

    fig.savefig(out_dir / "trial_structure.png")
    plt.close(fig)
    print("  [SAVED] trial_structure.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — ELECTRODE MAP
# ══════════════════════════════════════════════════════════════════════════════
def fig_electrode_map(out_dir: Path) -> None:
    """
    Draws a simplified top-down scalp schematic showing which
    electrodes belong to each cluster.
    """
    fig, ax = plt.subplots(figsize=(5, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.45, 1.55)

    # Head circle
    head = plt.Circle((0, 0), 1.0, fill=False,
                       edgecolor=C_NAVY, linewidth=2)
    ax.add_patch(head)

    # Nose
    nose_x = [-.07, 0, .07]
    nose_y = [1.0, 1.18, 1.0]
    ax.plot(nose_x, nose_y, color=C_NAVY, lw=2)

    # Ears
    for sign in [-1, 1]:
        ear = mpatches.Arc((sign * 1.0, 0), 0.16, 0.28,
                           angle=0, theta1=270, theta2=90,
                           color=C_NAVY, lw=2)
        ax.add_patch(ear)

    # Midline cross-hairs (faint)
    ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
    ax.axvline(0, color="#CCCCCC", lw=0.6, zorder=0)

    # ── Electrode positions (approximate 10-20 system) ───────────────────
    electrodes = {
        # N400 cluster — frontocentral
        "Fz":   (0.00,  0.55, C_BLUE,   14, "bold"),
        "FC1":  (-0.23, 0.36, C_BLUE,   13, "bold"),
        "FC2":  ( 0.23, 0.36, C_BLUE,   13, "bold"),
        "Cz":   (0.00,  0.00, C_BLUE,   14, "bold"),   # shared N400 & P600
        # P600 cluster — centroparietal
        "CP1":  (-0.23,-0.36, C_GREEN,  13, "bold"),
        "CP2":  ( 0.23,-0.36, C_GREEN,  13, "bold"),
        "Pz":   (0.00, -0.55, C_GREEN,  14, "bold"),
        # LAN cluster — left anterior
        "F3":   (-0.42, 0.47, C_ORANGE, 13, "bold"),
        # Right frontal
        "F4":   ( 0.42, 0.47, "#9B59B6", 13, "bold"),
        # Other reference electrodes (smaller, gray)
        "Fp1":  (-0.28, 0.85, C_GRAY, 10, "normal"),
        "Fp2":  ( 0.28, 0.85, C_GRAY, 10, "normal"),
        "F7":   (-0.72, 0.52, C_GRAY, 10, "normal"),
        "F8":   ( 0.72, 0.52, C_GRAY, 10, "normal"),
        "T7":   (-0.95, 0.0,  C_GRAY, 10, "normal"),
        "T8":   ( 0.95, 0.0,  C_GRAY, 10, "normal"),
        "O1":   (-0.28,-0.88, C_GRAY, 10, "normal"),
        "O2":   ( 0.28,-0.88, C_GRAY, 10, "normal"),
        "Oz":   (0.00, -0.95, C_GRAY, 10, "normal"),
    }

    for name, (x, y, color, fs, fw) in electrodes.items():
        is_key = fw == "bold"
        r = 0.072 if is_key else 0.042
        circle = plt.Circle((x, y), r,
                             color=color,
                             alpha=0.85 if is_key else 0.4,
                             zorder=3)
        ax.add_patch(circle)
        if is_key:
            ax.text(x, y, name, ha="center", va="center",
                    fontsize=fs - 2, fontweight="bold",
                    color="white", zorder=4)
        else:
            ax.text(x, y + 0.12, name, ha="center", va="center",
                    fontsize=9, color=C_GRAY, zorder=4)

    # Note about missing electrodes
    ax.text(0, -1.32,
            "FCz and CPz absent from cap — FC1/FC2 and CP1/CP2 used as substitutes",
            ha="center", va="center", fontsize=8.5,
            color=C_GRAY, style="italic")

    # Legend
    legend_elements = [
        mpatches.Patch(color=C_BLUE,   label="N400 cluster  (Fz, FC1, FC2, Cz)"),
        mpatches.Patch(color=C_GREEN,  label="P600 cluster  (Cz, CP1, CP2, Pz)"),
        mpatches.Patch(color=C_ORANGE, label="LAN cluster   (F3, FC1)"),
        mpatches.Patch(color="#9B59B6",label="Right frontal (F4, FC2)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              bbox_to_anchor=(-1.3, 1.5), fontsize=8.5,
              frameon=False, handlelength=1.2)

    ax.set_title("Electrode clusters for ERP feature extraction",
                 fontsize=11, pad=8, color=C_NAVY)

    fig.savefig(out_dir / "electrode_map.png")
    plt.close(fig)
    print("  [SAVED] electrode_map.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — ACCURACY COMPARISON BAR CHART
# ══════════════════════════════════════════════════════════════════════════════
def fig_accuracy_comparison(out_dir: Path) -> None:
    """
    Three-bar chart: chance baseline, 2-feature, 10-feature.
    """
    labels = ["Chance\nbaseline", "2-feature\n(n400 + p600 mean)", "10-feature\nextended"]
    values = [33.33, 35.63, 36.14]
    colors = [C_GRAY, C_TEAL, C_BLUE]
    hatches = ["//", "", ""]

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(labels, values, color=colors, width=0.5,
                  edgecolor="white", linewidth=0.8,
                  zorder=3)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
        bar.set_alpha(0.85)

    # Chance line
    ax.axhline(33.33, color=C_GRAY, linestyle="--",
               linewidth=1.2, zorder=4, alpha=0.7)
    ax.text(2.38, 33.55, "chance (33.33%)",
            ha="right", va="bottom", fontsize=8.5, color=C_GRAY)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + 0.08,
                f"{val:.2f}%",
                ha="center", va="bottom",
                fontsize=9.5, fontweight="bold",
                color=C_NAVY)

    # p-value annotations
    ax.text(1, 36.1, "p = 0.001", ha="center", fontsize=8, color=C_GRAY)
    ax.text(2, 36.62, "p < 0.0001", ha="center", fontsize=8, color=C_GRAY)

    ax.set_ylim(30, 38.5)
    ax.set_ylabel("Balanced accuracy (%)", color=C_NAVY)
    ax.set_title("Single-trial classification accuracy\n"
                 "Leave-One-Subject-Out cross-validation, 54 subjects",
                 color=C_NAVY, pad=8)
    ax.yaxis.grid(True, alpha=0.35, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)

    fig.savefig(out_dir / "accuracy_comparison.png")
    plt.close(fig)
    print("  [SAVED] accuracy_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════
def fig_confusion_matrix(clf_dir: Path, out_dir: Path) -> None:
    """
    Heatmap of the aggregated confusion matrix.
    Falls back to hardcoded values from the 10-feature LOSO run
    if the CSV file is not found.
    """
    cm_path = clf_dir / "confusion_matrix.csv"

    if cm_path.exists():
        df = pd.read_csv(cm_path, index_col=0)
        cm = df.values.astype(int)
    else:
        print(f"  NOTE: confusion_matrix.csv not found — using values from run output")
        # Values from the 10-feature LOSO run (n=6,454 trials)
        # Rows = true label, Cols = predicted label
        # Order: well_formed, semantically_implausible, syntactically_invalid
        cm = np.array([
            [892, 567, 689],   # true: well_formed
            [788, 636, 728],   # true: semantically_implausible
            [798, 552, 804],   # true: syntactically_invalid
        ], dtype=int)
    n_per_class = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / n_per_class * 100

    tick_labels = ["well_formed", "semantic\nimplausible", "syntactic\ninvalid"]

    fig, ax = plt.subplots(figsize=(6, 5))

    # Manual heatmap — seaborn is not available everywhere
    vmax = cm.max()
    for i in range(3):
        for j in range(3):
            val   = cm[i, j]
            pct   = cm_pct[i, j]
            is_diag = i == j
            intensity = val / vmax
            if is_diag:
                face = plt.cm.Blues(0.35 + 0.5 * intensity)
            else:
                face = plt.cm.Greys(0.04 + 0.18 * intensity)

            rect = mpatches.FancyBboxPatch(
                (j - 0.45, 2 - i - 0.45), 0.9, 0.9,
                boxstyle="round,pad=0.04",
                facecolor=face,
                edgecolor="white", linewidth=1.5,
                zorder=2
            )
            ax.add_patch(rect)

            text_color = "white" if is_diag and intensity > 0.3 else C_NAVY
            ax.text(j, 2 - i + 0.1, f"{val:,}",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color=text_color, zorder=3)
            ax.text(j, 2 - i - 0.18, f"({pct:.1f}%)",
                    ha="center", va="center",
                    fontsize=9, color=text_color, zorder=3)

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["pred:\n" + l for l in tick_labels],
                       fontsize=9.5)
    ax.set_yticklabels(["true:\n" + l for l in reversed(tick_labels)],
                       fontsize=9.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"Confusion matrix  —  aggregated across all 54 LOSO folds\n"
                 f"(n = {cm.sum():,} trials total)",
                 color=C_NAVY, pad=10)

    fig.savefig(out_dir / "confusion_matrix.png")
    plt.close(fig)
    print("  [SAVED] confusion_matrix.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — GRAND AVERAGE ERP WAVEFORMS
# ══════════════════════════════════════════════════════════════════════════════
def fig_grand_avg_erp(erp_dir: Path, out_dir: Path) -> None:
    """
    If grand_average_waveforms.csv exists: plots full waveforms.
    If not: plots grouped bar chart of measured window means —
    real values from the 06_averaged_erp_analysis.py output.
    """
    erp_path = erp_dir / "grand_average_waveforms.csv"

    if erp_path.exists():
        df    = pd.read_csv(erp_path)
        times = df["time_ms"].values
        cond_map = {
            "WF_n400_cluster":  ("well_formed",             C_BLUE,   "-",  2.0),
            "SEM_n400_cluster": ("semantically implausible", C_TEAL,  "--", 1.8),
            "SYN_n400_cluster": ("syntactically invalid",   C_ORANGE, "-.", 2.0),
        }
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for col, (label, color, ls, lw) in cond_map.items():
            if col not in df.columns:
                continue
            ax.plot(times, -df[col].values, color=color,
                    linestyle=ls, linewidth=lw, label=label, zorder=3)
        ax.invert_yaxis()
        ax.axvspan(300, 500, alpha=0.12, color=C_BLUE, zorder=1)
        ax.axvspan(500, 800, alpha=0.10, color=C_ORANGE, zorder=1)
        ax.axvline(0, color="#AAAAAA", linewidth=0.8, linestyle="--")
        ax.text(400, -0.5, "N400", ha="center", fontsize=8.5, color=C_BLUE)
        ax.text(650, -0.5, "P600", ha="center", fontsize=8.5, color=C_ORANGE)
        ax.set_xlabel("Time (ms)", color=C_NAVY)
        ax.set_ylabel("Amplitude — μV  (negative up)", color=C_NAVY)
        ax.set_xlim(-120, 820)
        ax.yaxis.grid(True, alpha=0.25, color="#DDDDDD")
        subtitle = ""

    else:
        print("  NOTE: grand_average_waveforms.csv not found — "
              "plotting measured window means from analysis output")
        # Real values from 06_averaged_erp_analysis.py
        data = {
            "well_formed":              [3.06, 3.10],
            "semantically implausible": [3.01, 2.95],
            "syntactically invalid":    [1.30, 1.89],
        }
        windows = ["N400 window\n(300-500 ms)", "P600 window\n(500-800 ms)"]
        colors  = [C_BLUE, C_TEAL, C_ORANGE]
        x       = np.arange(2)
        width   = 0.22
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for idx, (cond, vals) in enumerate(data.items()):
            offset = (idx - 1) * (width + 0.03)
            bars   = ax.bar(x + offset, vals, width,
                            label=cond, color=colors[idx],
                            alpha=0.85, edgecolor="white",
                            linewidth=0.8, zorder=3)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        val + 0.06, f"{val:.2f}",
                        ha="center", va="bottom",
                        fontsize=8, color=C_NAVY)
        ax.set_xticks(x)
        ax.set_xticklabels(windows, fontsize=10)
        ax.set_ylabel("Mean amplitude (μV)", color=C_NAVY)
        ax.yaxis.grid(True, alpha=0.3, color="#CCCCCC", zorder=0)
        ax.set_axisbelow(True)
        subtitle = "\n(window means from 54-subject averaged ERP analysis)"

    ax.axhline(0, color="#AAAAAA", linewidth=0.8, zorder=2)
    ax.legend(fontsize=9.5, frameon=False)
    ax.set_title("ERP amplitude by condition — frontocentral cluster"
                 " (Fz, FC1, FC2, Cz)" + subtitle,
                 color=C_NAVY, pad=8, fontsize=10)

    fig.savefig(out_dir / "grand_avg_erp.png")
    plt.close(fig)
    print("  [SAVED] grand_avg_erp.png")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
def fig_feature_importance(clf_dir: Path, out_dir: Path) -> None:
    """
    Horizontal bar chart of feature importance (mean |coefficient|
    across LOSO folds after StandardScaler normalization).
    Falls back to hardcoded values from the 10-feature LOSO run.
    """
    coef_path = clf_dir / "feature_coefficients.csv"
    if coef_path.exists():
        df = pd.read_csv(coef_path).sort_values("importance", ascending=True)
    else:
        print("  NOTE: feature_coefficients.csv not found — "
              "using values from run output")
        records = [
            {"feature": "n400_peak_lat_ms",  "importance": 0.0322},
            {"feature": "n400_peak_amp",      "importance": 0.0333},
            {"feature": "p600_peak_lat_ms",  "importance": 0.0340},
            {"feature": "early_mean",         "importance": 0.0594},
            {"feature": "lan_mean",           "importance": 0.0605},
            {"feature": "broad_n400_mean",    "importance": 0.0922},
            {"feature": "right_frontal_mean", "importance": 0.0952},
            {"feature": "p600_peak_amp",      "importance": 0.1094},
            {"feature": "p600_mean",          "importance": 0.1173},
            {"feature": "n400_mean",          "importance": 0.1787},
        ]
        df = pd.DataFrame(records)

    # Assign cluster colors
    cluster_colors = {
        "early_mean":           C_GRAY,
        "n400_mean":            C_BLUE,
        "n400_peak_amp":        C_BLUE,
        "n400_peak_lat_ms":     C_BLUE,
        "broad_n400_mean":      C_BLUE,
        "p600_mean":            C_GREEN,
        "p600_peak_amp":        C_GREEN,
        "p600_peak_lat_ms":     C_GREEN,
        "lan_mean":             C_ORANGE,
        "right_frontal_mean":   "#9B59B6",
    }

    colors = [cluster_colors.get(f, C_GRAY) for f in df["feature"]]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.barh(df["feature"], df["importance"],
                   color=colors, height=0.62,
                   edgecolor="white", linewidth=0.6,
                   alpha=0.88, zorder=3)

    # Value labels
    for bar, val in zip(bars, df["importance"]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}",
                va="center", ha="left",
                fontsize=8.5, color=C_NAVY)

    ax.set_xlabel("Mean |coefficient|  (StandardScaler-normalized)", color=C_NAVY)
    ax.set_title("Feature importance — mean absolute logistic regression coefficient\n"
                 "averaged across 54 LOSO folds",
                 color=C_NAVY, pad=8)
    ax.xaxis.grid(True, alpha=0.3, color="#CCCCCC", zorder=0)
    ax.set_axisbelow(True)

    # Legend for clusters
    legend_elements = [
        mpatches.Patch(color=C_BLUE,   label="N400 cluster"),
        mpatches.Patch(color=C_GREEN,  label="P600 cluster"),
        mpatches.Patch(color=C_ORANGE, label="LAN cluster"),
        mpatches.Patch(color="#9B59B6",label="Right frontal"),
        mpatches.Patch(color=C_GRAY,   label="Control window"),
    ]
    ax.legend(handles=legend_elements, loc="lower right",
              fontsize=8.5, frameon=False)

    fig.savefig(out_dir / "feature_importance.png")
    plt.close(fig)
    print("  [SAVED] feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def build_args():
    p = argparse.ArgumentParser(description="Generate all report figures")
    p.add_argument("--output-dir", default="outputs/report_figures",
                   help="Directory to save all figures")
    p.add_argument("--clf-dir", default="outputs/classification_extended",
                   help="Directory containing classification outputs")
    p.add_argument("--erp-dir", default="outputs/averaged_erp",
                   help="Directory containing averaged ERP outputs")
    return p.parse_args()


def main():
    args     = build_args()
    out_dir  = Path(args.output_dir)
    clf_dir  = Path(args.clf_dir)
    erp_dir  = Path(args.erp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Generating report figures → {out_dir}\n")

    print("  [1/6] Trial structure diagram...")
    fig_trial_structure(out_dir)

    print("  [2/6] Electrode map...")
    fig_electrode_map(out_dir)

    print("  [3/6] Accuracy comparison bar chart...")
    fig_accuracy_comparison(out_dir)

    print("  [4/6] Confusion matrix heatmap...")
    fig_confusion_matrix(clf_dir, out_dir)

    print("  [5/6] Grand average ERP waveforms...")
    fig_grand_avg_erp(erp_dir, out_dir)

    print("  [6/6] Feature importance chart...")
    fig_feature_importance(clf_dir, out_dir)

    print(f"\n  All figures saved to: {out_dir}")
    print("  Copy them to the same folder as eeg_course_report.tex")
    print("  Then compile with: pdflatex eeg_course_report.tex\n")


if __name__ == "__main__":
    main()