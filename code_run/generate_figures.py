#!/usr/bin/env python3
"""
Unified figure generation for the Character Counting paper.

Usage:
    python generate_figures.py            # Generate all figures
    python generate_figures.py 1 2 4      # Generate specific figures
    python generate_figures.py --list      # List available figures
    python generate_figures.py --data-file runs/<id>/summary.json
"""

import json
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

from math import pi

# ── Shared constants ──────────────────────────────────────────────────────

# By default we read the *generated* summary JSON (see `run_evaluation.py`).
_HERE = os.path.dirname(os.path.abspath(__file__))
# Try real results first, fall back to placeholder
_REAL_RESULTS = os.path.join(_HERE, "experimental_results_8models.json")
_PLACEHOLDER  = os.path.join(_HERE, "experimental_results_8models_PLACEHOLDER.json")
DATA_FILE = _REAL_RESULTS if os.path.exists(_REAL_RESULTS) else _PLACEHOLDER
OUT_DIR = os.path.join(_HERE, "..", "paper_latex")

MODELS = [
    "Llama-3.1-8B", "Qwen2.5-7B", "Gemma-2-9B", "Mistral-7B",
    "Yi-1.5-9B", "GLM-4-9B", "MiniCPM4-8B", "InternLM2.5-7B",
]

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]

MODEL_COLORS = dict(zip(MODELS, COLORS))


def _clean_ax(ax):
    """Remove top/right spines for cleaner look."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, name):
    path = f"{OUT_DIR}/{name}"
    fig.savefig(path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


# ── Figure 1: Accuracy vs Word Length (line chart) ────────────────────────

def figure1(data):
    d = data["figures"]["figure1_accuracy_vs_length"]
    fig, ax = plt.subplots(figsize=(10, 6))

    for m in MODELS:
        ax.plot(d["x_axis"], d["data"][m], marker="o", lw=2, ms=4,
                color=MODEL_COLORS[m], label=m)

    ax.set_xlabel("Word Length (characters)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, ls="--")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    _clean_ax(ax)
    fig.tight_layout()
    _save(fig, "figure1.pdf")


# ── Figure 2: Prompting Strategies (grouped bar chart) ────────────────────

def figure2(data):
    d = data["figures"]["figure2_prompting_strategies"]
    strategies = d["x_axis"]
    x = np.arange(len(strategies))
    w = 0.1

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 3.5) * w, d["data"][m], w,
               label=m, color=MODEL_COLORS[m])

    ax.set_xlabel("Prompting Strategy", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(["Zero-shot", "Few-shot", "Chain-of-Thought",
                         "Character-Decomposition"], fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, ls="--", axis="y")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9, ncol=2)
    _clean_ax(ax)
    fig.tight_layout()
    _save(fig, "figure2.pdf")


# ── Figure 3: Tokenization Impact Scatter Plot ────────────────────────────

def figure3(_data):
    """Scatter plot with regression: token count vs accuracy (REAL points)."""
    d = _data["figures"]["figure3_tokenization_impact"]
    pts = d["points"]
    reg = d.get("regression") or {}
    token_counts = np.array([p["token_count"] for p in pts], dtype=float)
    accuracy = np.array([p["accuracy"] for p in pts], dtype=float)
    slope = float(reg.get("slope", 0.0))
    intercept = float(reg.get("intercept", 0.0))
    r2 = reg.get("r2", None)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(token_counts, accuracy, alpha=0.5, s=30, c="#4A90E2",
               edgecolors="white", linewidth=0.5)

    x_line = np.linspace(token_counts.min(), token_counts.max(), 100)
    y_line = slope * x_line + intercept
    if r2 is None:
        label = f"Regression (slope={slope*100:.1f}%/token)"
    else:
        label = f"Regression (R²={float(r2):.3f}, slope={slope*100:.1f}%/token)"
    ax.plot(x_line, y_line, "r-", lw=2, label=label)

    ax.set_xlabel("Token Count", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0.1, 1.0)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3, ls="--")
    _clean_ax(ax)
    fig.tight_layout()
    _save(fig, "figure3.pdf")


# ── Figure 4: Error Distribution (heatmap) ────────────────────────────────

def figure4(data):
    d = data["figures"]["figure4_error_distribution"]
    hm = np.array(d["data"])

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(hm, cmap="YlOrRd", aspect="auto", vmin=0, vmax=0.25)

    ax.set_xticks(np.arange(len(d["x_labels"])))
    ax.set_yticks(np.arange(len(d["y_labels"])))
    ax.set_xticklabels(d["x_labels"], fontsize=10)
    ax.set_yticklabels(d["y_labels"], fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Error Rate", rotation=270, labelpad=20, fontsize=11)

    for i in range(len(d["y_labels"])):
        for j in range(len(d["x_labels"])):
            ax.text(j, i, f"{hm[i, j]:.3f}", ha="center", va="center",
                    color="black", fontsize=8)

    ax.set_xlabel("Error Type", fontsize=12)
    ax.set_ylabel("Model", fontsize=12)
    fig.tight_layout()
    _save(fig, "figure4.pdf")


# ── Figure 5: Cross-Model Radar Chart ─────────────────────────────────────

def figure5(data):
    rd = data["figures"]["figure5_cross_model_radar"]["data"]
    categories = ["Simple\nRepeated", "Complex", "Multi-\nLanguage",
                   "Position-\nBased", "Case\nSensitive"]
    n = len(categories)
    angles = [i / n * 2 * pi for i in range(n)] + [0]

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection="polar"),
                           dpi=300)
    for i, m in enumerate(MODELS):
        vals = rd[m] + rd[m][:1]
        ax.plot(angles, vals, "o-", lw=2, label=m, color=COLORS[i])
        ax.fill(angles, vals, alpha=0.15, color=COLORS[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.tick_params(axis="x", pad=15)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], size=8)
    ax.grid(True, ls="--", alpha=0.7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    fig.tight_layout()
    _save(fig, "figure5.pdf")


# ── Dispatcher ────────────────────────────────────────────────────────────

FIGURES = {
    "1": ("Accuracy vs Word Length (line)", figure1),
    "2": ("Prompting Strategies (grouped bar)", figure2),
    "3": ("Tokenization Impact (scatter + regression)", figure3),
    "4": ("Error Distribution (heatmap)", figure4),
    "5": ("Cross-Model Radar Chart", figure5),
}


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("figures", nargs="*", help="Figure numbers (e.g. 1 2 4)")
    parser.add_argument("--list", action="store_true", help="List available figures")
    parser.add_argument("--data-file", default=DATA_FILE, help="Path to generated summary JSON")
    parser.add_argument("--out-dir", default=OUT_DIR, help="Output directory for generated PDFs")
    args = parser.parse_args()

    if args.list:
        for k, (desc, _) in FIGURES.items():
            print(f"  Figure {k}: {desc}")
        return

    OUT_DIR = args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    targets = args.figures if args.figures else list(FIGURES.keys())

    # Load data once
    with open(args.data_file, "r") as f:
        data = json.load(f)

    for fig_id in targets:
        if fig_id not in FIGURES:
            print(f"  [SKIP] Unknown figure: {fig_id}")
            continue
        desc, fn = FIGURES[fig_id]
        print(f"Figure {fig_id}: {desc}")
        fn(data)

    print("Done.")


if __name__ == "__main__":
    main()
