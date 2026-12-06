"""Build the paper's vector figures from saved experiment aggregates.

The figures use a two-column layout and read the reports for iterations
5, 6b, and 7. The script writes no experiment outputs.

- budget.pdf: fixed-feature J, full J, and visible pattern recall by budget.
- fidelity_vs_recall.pdf: full J versus pattern recall at k = 5.
- decoys.pdf: change in G-structure Fid+ and the proportion citing a decoy.
- robust.pdf: classical and robust full J.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from budget_report import COLORS, MARKERS  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from xai_aml.common import ROOT  # noqa: E402

FIGURE_DIR = ROOT / "docs" / "figures"
COLORS = {**COLORS, "G*": "#52514e"}
MARKERS = {**MARKERS, "G*": "h"}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#d9d9d9"
COLUMN, FULL = 3.3, 6.9
MODELS = ["M2", "M1"]
LEVELS = ["0.0", "0.25", "0.5", "1.0"]

ENGLISH_LABELS = {
    "G-complète": "G-full",
    "J à features fixes (log-odds)": "Fixed-feature J (log-odds)",
    "J complet (log-odds)": "Full J (log-odds)",
    "recall du pattern visible": "Visible pattern recall",
    "taille k (éléments)": "Budget k (items)",
    "justesse : recall du pattern visible": "Correctness: visible pattern recall",
    "fidélité : J complet (log-odds)": "Fidelity: full J (log-odds)",
    "leurres (part du contexte)": "Decoys (% of context)",
    "(a) ΔFid+ de G-structure": "(a) G-structure ΔFid+",
    "(b) cite un leurre (M2)": "(b) Cites a decoy (M2)",
    "J complet classique": "Classical full J",
    "J complet robuste": "Robust full J",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def label(text, language):
    return ENGLISH_LABELS.get(text, text) if language == "en" else text


def number(x, language):
    value = f"{round(x, 6):.6g}".replace("-", "−")
    return value.replace(".", ",") if language == "fr" else value


def percent(x, language):
    separator = " " if language == "fr" else ""
    return f"{100 * x:.0f}{separator}%"


def style(ax, language):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=2.5, width=0.6)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: number(x, language)))


def load(path):
    return json.loads((ROOT / path).read_text())


def handle(strategy, language, **kwargs):
    return Line2D([], [], color=COLORS[strategy], marker=MARKERS[strategy], label=label(strategy, language), **kwargs)


def budget_figure(iter5, out, language):
    """Plot fixed-feature J, full J, and recall by budget for M2 and M1."""
    budgets = iter5["budgets"]
    curves = iter5["curves"]
    panels = [("gain_fixed", ["E0", "E1", "E2", "E3", "G-structure"],
               "J à features fixes (log-odds)"),
              ("gain", ["E1", "E5", "E1+E5", "G-complète"], "J complet (log-odds)"),
              ("recall", ["E0", "E1", "E2", "E3", "G-structure", "G-complète"],
               "recall du pattern visible")]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.4))
    x = np.arange(len(budgets))
    used = []
    for i, model in enumerate(MODELS):
        for j, (key, strategies, panel_title) in enumerate(panels):
            ax = axes[i][j]
            style(ax, language)
            for strategy in strategies:
                y = [curves.get(f"{model}:{strategy}:{k}", {}).get(key, np.nan)
                     for k in budgets]
                if np.isnan(np.asarray(y, dtype=float)).all():
                    continue
                ax.plot(x, y, color=COLORS[strategy], marker=MARKERS[strategy],
                        markeredgecolor="white", markeredgewidth=0.4)
                if strategy not in used:
                    used.append(strategy)
            if key != "recall":
                ax.axhline(0, color=MUTED, linewidth=0.5)
            ax.set_xticks(x, [str(k) for k in budgets])
            separator = " :" if language == "fr" else ":"
            ax.set_title(f"{model}{separator} {label(panel_title, language)}", loc="left", color=INK)
            if i == 1:
                ax.set_xlabel(label("taille k (éléments)", language))
    order = ["E0", "E1", "E2", "E3", "E5", "E1+E5", "G-structure", "G-complète"]
    fig.legend(handles=[handle(s, language) for s in order if s in used], loc="lower center",
               ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.8, w_pad=1.2)
    fig.savefig(out / "budget.pdf")
    plt.close(fig)


def fidelity_recall_figure(iter5, out, language):
    """Plot full J versus visible pattern recall for each strategy at k = 5."""
    main = iter5["main_k5"]
    strategies = ["E0", "E1", "E2", "E3", "E5", "E1+E5", "G-structure", "G-complète", "G*"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    style(ax, language)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    for model, filled in (("M2", True), ("M1", False)):
        for strategy in strategies:
            s = main.get(f"{model}:{strategy}")
            if not s:
                continue
            recall = s["recall"] if s["recall"] == s["recall"] else 0.0
            color = COLORS[strategy]
            size = 46 if MARKERS[strategy] in ("*", "P", "X", "h") else 26
            ax.scatter(recall, s["gain"], s=size, marker=MARKERS[strategy], zorder=3,
                       facecolors=color if filled else "white", edgecolors=color,
                       linewidths=0.9)
    ax.axhline(0, color=MUTED, linewidth=0.5)
    ax.set_xlabel(label("justesse : recall du pattern visible", language))
    ax.set_ylabel(label("fidélité : J complet (log-odds)", language))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: number(x, language)))
    ax.set_xlim(-0.03, 0.53)
    ax.set_ylim(-14, 27)
    handles = [handle(s, language, linestyle="none") for s in strategies]
    handles += [Line2D([], [], color=MUTED, marker="o", linestyle="none", label="M2"),
                Line2D([], [], color=MUTED, marker="o", markerfacecolor="white",
                       linestyle="none", label="M1")]
    ax.legend(handles=handles, loc="upper right", ncol=3, frameon=True, framealpha=0.95,
              edgecolor=GRID, fontsize=6.5, handletextpad=0.3, columnspacing=0.8,
              labelspacing=0.35, borderpad=0.4)
    fig.savefig(out / "fidelity_vs_recall.pdf")
    plt.close(fig)


def decoys_figure(iter6b, out, language):
    """Plot change in G-structure Fid+ and M2 decoy citation rates."""
    levels = iter6b["levels"]
    x = np.arange(len(LEVELS))
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN, 2.05))
    for ax in (left, right):
        style(ax, language)
        ax.set_xticks(x, [percent(float(lv), language) for lv in LEVELS])
        ax.set_xlabel(label("leurres (part du contexte)", language))
    shades = {"M1": "#1f5fa8", "M2": "#c2410c"}
    markers = {"M1": "o", "M2": "s"}
    for model in ("M1", "M2"):
        zero = levels[f"{model}:chemins:0.0:G-structure"]["fid_plus"]
        for kind, dash in (("chemins", "-"), ("bruit", "--")):
            y = [levels[f"{model}:{kind}:{lv}:G-structure"]["fid_plus"] - zero
                 for lv in LEVELS]
            left.plot(x, y, color=shades[model], linestyle=dash, marker=markers[model],
                      markersize=3)
    left.axhline(0, color=MUTED, linewidth=0.5)
    left.set_title(label("(a) ΔFid+ de G-structure", language), loc="left")
    left.set_ylabel("log-odds")
    left.legend(handles=[Line2D([], [], color=shades[m], marker=markers[m], markersize=3,
                                label=m) for m in ("M1", "M2")],
                frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.32),
                ncol=2, handlelength=1.8, columnspacing=0.8)
    for strategy in ("E2", "E3", "G-structure"):
        for kind, dash in (("chemins", "-"), ("bruit", "--")):
            y = [levels[f"M2:{kind}:{lv}:{strategy}"]["cites_decoy"] for lv in LEVELS]
            right.plot(x, y, color=COLORS[strategy], linestyle=dash,
                       marker=MARKERS[strategy], markersize=3,
                       markeredgecolor="white", markeredgewidth=0.3)
    right.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: percent(x, language)))
    right.set_ylim(-0.03, 1.0)
    right.set_title(label("(b) cite un leurre (M2)", language), loc="left")
    right.legend(handles=[handle(s, language, markersize=3) for s in ("E2", "E3", "G-structure")],
                 frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.32),
                 ncol=3, handlelength=1.5, columnspacing=0.6, handletextpad=0.3)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "decoys.pdf")
    plt.close(fig)


def robust_figure(iter7, out, language):
    """Compare classical and robust full J for each strategy."""
    means = iter7["robust"]["means"]
    spearman = iter7["robust"]["spearman_gain"]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.75))
    for ax, model in zip(axes, MODELS):
        style(ax, language)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        classical = means[model]["classical_gain"]
        robust = means[model]["robust_gain"]
        for strategy, value in classical.items():
            size = 40 if MARKERS[strategy] in ("*", "P", "X", "h") else 22
            ax.scatter(value, robust[strategy], s=size, color=COLORS[strategy],
                       marker=MARKERS[strategy], edgecolors="white", linewidths=0.4,
                       zorder=3)
        correlation = number(round(spearman[model], 2), language)
        ax.set_title(f"{model} (Spearman {correlation})", loc="left")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: number(x, language)))
        ax.set_xlabel(label("J complet classique", language))
    axes[0].set_ylabel(label("J complet robuste", language))
    order = ["E0", "E1", "E2", "E3", "E5", "E1+E5", "G-structure", "G-complète", "G*"]
    fig.legend(handles=[handle(s, language, linestyle="none", markersize=3.5) for s in order],
               loc="lower center", ncol=5, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.17), columnspacing=0.8, handletextpad=0.2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "robust.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--language", choices=("fr", "en"), default="fr")
    language = parser.parse_args().language
    out = FIGURE_DIR / "en" if language == "en" else FIGURE_DIR

    iter5 = load("outputs/iter5/explanations.json")
    iter6b = load("outputs/iter6b/structure.json")
    iter7 = load("outputs/iter7/robustness.json")
    out.mkdir(parents=True, exist_ok=True)
    budget_figure(iter5, out, language)
    fidelity_recall_figure(iter5, out, language)
    decoys_figure(iter6b, out, language)
    robust_figure(iter7, out, language)
    print(f"Figures written to {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
