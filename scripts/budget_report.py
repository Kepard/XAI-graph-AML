"""Build iteration 5 tables and figures from explanations.parquet.

The main cohort has more than five context candidates per laundering
transaction. J5 compares G-full to E1+E5 at k = 5 using full log-odds
J = Fid+ − Fid−, a paired 95% bootstrap interval, and median time
below one second per explanation.
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from explanation_report import clean, display_name, fmt, group_of, share  # noqa: E402

from xai_aml.common import ROOT, load_config, write_json  # noqa: E402
from xai_aml.explanation_quality import bootstrap_ci  # noqa: E402

FIXED = ["E0", "E1", "E2", "E3", "E5", "E1+E5"]
GUIDED = ["G-structure", "G-complète"]
ORDER = [*FIXED, *GUIDED, "G*"]
# Use one color per strategy across figures.
COLORS = {"E0": "#e34948", "E1": "#2a78d6", "E2": "#eb6834", "E3": "#1baf7a",
          "G-structure": "#008300", "E5": "#eda100", "E1+E5": "#e87ba4",
          "G-complète": "#6250d6"}
MARKERS = {"E0": "o", "E1": "s", "E2": "^", "E3": "D", "G-structure": "P", "E5": "v",
           "E1+E5": "X", "G-complète": "*"}
PANELS = {"structure": (["E0", "E1", "E2", "E3", "G-structure"], "gain_fixed",
                        "Fixed-feature J (log-odds)"),
          "complète": (["E1", "E5", "E1+E5", "G-complète"], "gain",
                       "Full J (log-odds)")}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def with_e3_mean(frame, keys=("model", "tx_id", "budget")):
    """Average the two E3 seeds per target.

    keys identifies explanations. Iteration 6b also uses decoy kind and level.
    """
    keys = list(keys)
    e3 = frame[frame.strategy.isin(["E3", "E3 graine 43"])]
    if e3.empty:
        return frame
    numeric = e3.select_dtypes("number").columns.difference(keys)
    mean = e3.groupby(keys, as_index=False)[list(numeric)].mean()
    first = e3[e3.strategy == "E3"].drop(columns=list(numeric)).merge(mean, on=keys)
    return pd.concat([frame[~frame.strategy.isin(["E3", "E3 graine 43"])], first],
                     ignore_index=True)


def summary(part):
    keys = ["fid_plus_logit", "fid_minus_fixed_logit", "fid_minus_logit", "gain_fixed", "gain",
            "random_gain_fixed", "random_gain", "size", "n_transactions", "accounts",
            "characterization", "seconds", "model_calls"]
    out = {key: share(part[key].dropna()) for key in keys}
    # Evaluate correctness on targets with a visible pattern member.
    visible = part[part.mates_context.fillna(0) > 0]
    out.update(n=len(part), small=share((part["size"] <= 7).astype(float)),
               connected=share(part.connected.astype(float)),
               named=share((part["shape"] != "aucun").astype(float)),
               precision=share(visible.precision.dropna()), recall=share(visible.recall.dropna()),
               n_visible=len(visible),
               stability=share(part.stability_jaccard.dropna())
               if "stability_jaccard" in part else np.nan,
               median_seconds=float(part.seconds.median()))
    return out


def main_table(frame, models, budget):
    head = ("| Model | Strategy | n | Fid+ | Fixed Fid− | Full Fid− | Fixed-feature J | Full J "
            "| Control J | Items | Transactions | ≤ 7 | Connected | Precision | Recall "
            "| Time (ms) | Model calls | Perturbed Jaccard |")
    lines, out = [head, "|" + "---|" * 18], {}
    for model in models:
        for strategy in ORDER:
            rows = frame[(frame.model == model) & (frame.strategy == strategy)
                         & ((frame.budget == budget) | (frame.strategy == "G*"))]
            if rows.empty or (strategy == "G*" and budget != 5):
                continue
            s = summary(rows)
            out[f"{model}:{strategy}"] = s
            witness = s["random_gain"] if strategy not in ("E0", "E1", "E2", "E3", "G-structure") \
                else s["random_gain_fixed"]
            lines.append(
                f"| {model} | {display_name(strategy)} | {s['n']} | {fmt(s['fid_plus_logit'], 2)} "
                f"| {fmt(s['fid_minus_fixed_logit'], 2)} | {fmt(s['fid_minus_logit'], 2)} "
                f"| {fmt(s['gain_fixed'], 2)} | {fmt(s['gain'], 2)} | {fmt(witness, 2)} "
                f"| {fmt(s['size'], 1)} | {fmt(s['n_transactions'], 1)} | {fmt(s['small'], 2)} "
                f"| {fmt(s['connected'], 2)} | {fmt(s['precision'], 2)} | {fmt(s['recall'], 2)} "
                f"| {fmt(1000 * s['seconds'], 1)} | {fmt(s['model_calls'], 0)} "
                f"| {fmt(s['stability'], 2)} |")
    return lines, out


def curves(frame, models, budgets):
    out = {}
    for model in models:
        for strategy in [*FIXED, *GUIDED]:
            for k in budgets:
                rows = frame[(frame.model == model) & (frame.strategy == strategy)
                             & (frame.budget == k)]
                if not rows.empty:
                    visible = rows[rows.mates_context.fillna(0) > 0]
                    out[f"{model}:{strategy}:{k}"] = {
                        **{key: share(rows[key].dropna()) for key in
                           ("gain", "gain_fixed", "fid_plus_logit", "fid_minus_logit",
                            "fid_minus_fixed_logit", "seconds", "size")},
                        **{key: share(visible[key].dropna()) for key in ("precision", "recall")}}
    return out


def curve_table(points, models, budgets, key, strategies):
    lines = ["| Model | Strategy | " + " | ".join(f"k = {k}" for k in budgets) + " |",
             "|" + "---|" * (len(budgets) + 2)]
    for model in models:
        for strategy in strategies:
            cells = [fmt(points.get(f"{model}:{strategy}:{k}", {}).get(key), 2) for k in budgets]
            if any(c != "—" for c in cells):
                lines.append(f"| {model} | {display_name(strategy)} | " + " | ".join(cells) + " |")
    return lines


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelcolor="#52514e", labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_curves(points, models, budgets, key_of, panels, path, ylabel_of, title):
    """Plot one row per model and one column per comparison."""
    fig, axes = plt.subplots(len(models), len(panels), figsize=(7.0, 2.6 * len(models)),
                             squeeze=False, facecolor=SURFACE)
    x = np.arange(len(budgets))
    for i, model in enumerate(models):
        for j, (panel, strategies) in enumerate(panels.items()):
            ax = axes[i][j]
            style(ax)
            for strategy in strategies:
                y = [points.get(f"{model}:{strategy}:{k}", {}).get(key_of(panel)) for k in budgets]
                y = np.array([np.nan if v is None else v for v in y], dtype=float)
                if np.isnan(y).all():
                    continue
                ax.plot(x, y, color=COLORS[strategy], linewidth=2, solid_capstyle="round",
                        solid_joinstyle="round", marker=MARKERS[strategy], markersize=6,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=display_name(strategy))
            ax.set_xticks(x, [str(k) for k in budgets])
            ax.set_title(f"{model} — {display_name(panel)}", fontsize=9, color=INK, loc="left")
            ax.set_ylabel(ylabel_of(panel), fontsize=8, color="#52514e")
            if i == len(models) - 1:
                ax.set_xlabel("Budget k (items)", fontsize=8, color="#52514e")
            if i == 0:
                ax.legend(fontsize=7, frameon=False, ncol=2, labelcolor="#52514e")
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def star_table(frame, models):
    star = frame[frame.strategy == "G*"]
    lines = ["| Model | Target | n | Mean items | Median | ≤ 3 | Sufficiency reached "
             "| Includes format | Includes absence | Includes a named group | Includes a single transfer |",
             "|" + "---|" * 11]
    out = {}
    for model in models:
        part = star[star.model == model]
        for name, rows in (("blanchiments détectés", part[(part.cohort == "blanchiment")
                                                          & part.detected]),
                           ("blanchiments manqués", part[(part.cohort == "blanchiment")
                                                         & ~part.detected]),
                           ("fausses alertes", part[part.cohort == "fausse alerte"])):
            if rows.empty:
                continue
            units = rows.units.map(list)
            stats = {
                "n": len(rows), "size": share(rows["size"]),
                "median": float(rows["size"].median()),
                "at_most_3": share((rows["size"] <= 3).astype(float)),
                "sufficient": share((rows.p_keep >= 0.9 * rows.p_original).astype(float)),
                "format": share(units.map(lambda u: "format" in u).astype(float)),
                "absence": share(rows.absences.map(len).gt(0).astype(float)),
                "unit": share(units.map(lambda u: any(n.startswith(("éventail", "virements",
                                                                    "cycle", "chaîne"))
                                                      for n in u)).astype(float)),
                "single": share(units.map(lambda u: any(n.startswith("transaction ")
                                                        for n in u)).astype(float))}
            out[f"{model}:{name}"] = stats
            lines.append(f"| {model} | {display_name(name)} | {stats['n']} | {fmt(stats['size'], 1)} "
                         f"| {fmt(stats['median'], 0)} | {stats['at_most_3']:.0%} "
                         f"| {stats['sufficient']:.0%} | {stats['format']:.0%} "
                         f"| {stats['absence']:.0%} | {stats['unit']:.0%} "
                         f"| {stats['single']:.0%} |")
    return lines, out


def units_by_pattern(frame, models):
    """Report the share of explanations citing each evidence type, by pattern."""
    star = frame[(frame.strategy == "G*") & (frame.cohort == "blanchiment")]
    kinds = {"format": lambda u: "format" in u, "ports": lambda u: "ports" in u,
             "montant": lambda u: "montant" in u,
             "relation nouvelle": lambda u: "relation nouvelle" in u,
             "émetteur ou destinataire sans passé": lambda u: any("sans passé" in n for n in u),
             "éventail ou virements": lambda u: any(n.startswith(("éventail", "virements"))
                                                    for n in u),
             "cycle ou chaîne": lambda u: any(n.startswith(("cycle", "chaîne")) for n in u),
             "transaction isolée": lambda u: any(n.startswith("transaction ") for n in u)}
    lines = ["| Model | Pattern | n | " + " | ".join(map(display_name, kinds)) + " |", "|" + "---|" * (len(kinds) + 3)]
    out = {}
    for model in models:
        part = star[star.model == model]
        for pattern in ["locaux", "longs", "hors motif", *sorted(
                p for p in part.pattern.dropna().unique() if p != "hors motif")]:
            rows = part[part.group == pattern] if pattern in ("locaux", "longs", "hors motif") \
                else part[part.pattern == pattern]
            if rows.empty:
                continue
            units = rows.units.map(list)
            values = {name: share(units.map(test).astype(float)) for name, test in kinds.items()}
            out[f"{model}:{pattern}"] = {"n": len(rows), **values}
            lines.append(f"| {model} | {display_name(pattern)} | {len(rows)} | "
                         + " | ".join(f"{v:.0%}" for v in values.values()) + " |")
    return lines, out


def milestone(frame, models, repeats, seed):
    rng = np.random.default_rng(seed)
    result, lines = {}, ["| Model | Comparison | J difference | 95% CI | n "
                         "| Median time (ms) |", "|---|---|---|---|---|---|"]
    for model in models:
        part = frame[(frame.model == model) & (frame.budget == 5)].set_index(["strategy", "tx_id"])
        pairs = (("G-complète", "E1+E5", "gain"), ("G-complète", "E5", "gain"),
                 ("G-structure", "E1", "gain_fixed"), ("G-structure", "E3", "gain_fixed"))
        for guided, fixed, key in pairs:
            if fixed not in part.index.get_level_values(0):
                continue
            a, b = part.loc[guided][key], part.loc[fixed][key]
            common = a.index.intersection(b.index)
            diff = (a.loc[common] - b.loc[common]).to_numpy()
            ci = bootstrap_ci(diff, repeats, rng)
            ci["median_seconds"] = float(part.loc[guided].seconds.median())
            result[f"{model}:{guided}-{fixed}"] = ci
            lines.append(f"| {model} | {display_name(guided)} − {fixed} ({key}) | {fmt(ci['mean'], 2)} "
                         f"| [{fmt(ci['low'], 2)} ; {fmt(ci['high'], 2)}] | {ci['n']} "
                         f"| {fmt(1000 * ci['median_seconds'], 0)} |")
    met = any(v["low"] > 0 and v["median_seconds"] < 1.0 for key, v in result.items()
              if key.endswith("G-complète-E1+E5"))
    return result, met, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter5.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    out = ROOT / config["output"]
    budgets = config["explanation"]["budgets"]
    run = json.loads((out / "run.json").read_text())
    frame = with_e3_mean(pd.read_parquet(out / "explanations.parquet"))
    frame["group"] = [group_of(p) if c == "blanchiment" else "fausse alerte"
                      for p, c in zip(frame.pattern, frame.cohort)]
    models = list(config["models"])
    positives = frame[frame.cohort == "blanchiment"]
    main = positives[positives.n_candidates > 5]
    main_lines, main_out = main_table(main, models, 5)
    points = curves(main, models, budgets)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    panels = {name: strategies for name, (strategies, _, _) in PANELS.items()}
    plot_curves(points, models, budgets, lambda p: PANELS[p][1], panels,
                figures / "gain_budget.png", lambda p: PANELS[p][2],
                "Gain J = Fid+ − Fid− by budget (laundering cases, context > 5)")
    plot_curves(points, models, budgets, lambda p: "recall",
                {"justesse": ["E0", "E1", "E2", "E3", "G-structure", "G-complète"]},
                figures / "recall_budget.png", lambda p: "Visible pattern recall",
                "Correctness by budget (laundering patterns, context > 5)")
    star_lines, star_out = star_table(frame, models)
    pattern_lines, pattern_out = units_by_pattern(frame, models)
    j5, j5_met, j5_lines = milestone(main, models, config["explanation"]["bootstrap"],
                                     config["seed"])
    detected = main[main.detected & ((main.budget == 5) | (main.strategy == "G*"))]
    decision_lines = ["| Model | Strategy | n | Alert lost without E | Kept with E alone "
                      "(full) | Kept with E alone (fixed features) |",
                      "|---|---|---|---|---|---|"]
    decision_out = {}
    for model in models:
        for strategy in ORDER:
            rows = detected[(detected.model == model) & (detected.strategy == strategy)]
            if rows.empty:
                continue
            values = [share(rows[c].astype(float)) for c in
                      ("alert_lost_on_removal", "alert_kept_alone", "alert_kept_alone_fixed")]
            decision_out[f"{model}:{strategy}"] = {"n": len(rows), "values": values}
            decision_lines.append(f"| {model} | {display_name(strategy)} | {len(rows)} | "
                                  + " | ".join(f"{v:.0%}" for v in values) + " |")
    e3 = pd.read_parquet(out / "explanations.parquet")
    e3 = e3[(e3.strategy == "E3") & (e3.cohort == "blanchiment") & (e3.n_candidates > 5)]
    seed_jaccard = {int(k): share(g.seed_jaccard) for k, g in e3.groupby("budget")}
    report = {
        "budgets": budgets, "thresholds": run["thresholds"], "cohort": run["cohort"],
        "absence_delays_seconds": run["absence_delays_seconds"],
        "main_k5": main_out, "curves": points, "decision": decision_out,
        "g_star": star_out, "units_by_pattern": pattern_out,
        "milestone_j5": {"met": j5_met, "comparisons": j5}, "e3_seed_jaccard": seed_jaccard,
        "cost": {"cypher_seconds": run["cypher_seconds"], "units_seconds": run["units_seconds"],
                 "units_profiles": run["units_profiles"],
                 "explanation_seconds": run["explanation_seconds"]},
    }
    write_json(out / "explanations.json", clean(report))
    text = [
        f"Budgets k = {budgets} count transactions, feature groups, and absences. "
        f"Iteration 4 includes {run['cohort']['positives']} laundering cases and false "
        f"alertes ({', '.join(f'{m} {n}' for m, n in run['cohort']['false_alerts'].items())}). "
        f"Synthetic transaction delays are {run['absence_delays_seconds']} seconds. E3 averages "
        "two seeds.", "",
        "## k = 5 for laundering targets with more than five context candidates", "",
        "Fid+, Fid−, and J are log-odds differences. The control J uses random evidence of the same composition "
        "(fixed features for structural strategies and full J otherwise). G* uses a variable budget "
        "up to 20 items.", "", *main_lines, "",
        "## Fixed-feature J by budget", "",
        *curve_table(points, models, budgets, "gain_fixed", [*FIXED, *GUIDED]), "",
        "## Full J by budget", "",
        *curve_table(points, models, budgets, "gain", [*FIXED, *GUIDED]), "",
        "## Visible pattern recall by budget", "",
        *curve_table(points, models, budgets, "recall", ["E0", "E1", "E2", "E3", *GUIDED]), "",
        "## Time per explanation (ms) by budget", "",
        *curve_table({key: {**v, "seconds": 1000 * v["seconds"]} for key, v in points.items()},
                     models, budgets, "seconds", [*FIXED, *GUIDED]), "",
        "## Decisions at the threshold (detected laundering, context > 5, k = 5 and G*)", "",
        *decision_lines, "",
        f"## Milestone J5 : {'met' if j5_met else 'unmet'}", "", *j5_lines, "",
        "## G* size needed to preserve 90% of the score (entire cohort)", "",
        *star_lines, "",
        "## Evidence cited by G* by laundering pattern", "", *pattern_lines, "",
        f"## E3 stability across seeds (Jaccard, context > 5) : "
        f"{ {k: round(v, 2) for k, v in seed_jaccard.items()} }", "",
        "Figures `figures/gain_budget.png`, `figures/recall_budget.png`.",
    ]
    (out / "explanations.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
