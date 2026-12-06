"""Report graph structure experiments for the weekday window (6a) and local decoys (6b).

Part 6a compares the graphs in Cypher, predictors, k = 5 explanations,
and replication criteria R1–R7. Part 6b reports the local decoy analysis
on targets where an alternative path is possible. J6 requires a
negative paired change in G-structure Fid+ between zero and 100% path
decoys, and a larger decrease than the matched noise control, for at
least one model.
"""

import argparse
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from budget_report import COLORS, GRID, INK, MARKERS, SURFACE, style, with_e3_mean  # noqa: E402
from budget_report import milestone as j5_milestone  # noqa: E402
from explanation_report import clean, display_name, fmt, share  # noqa: E402

from xai_aml.common import ROOT, load_config, write_json  # noqa: E402
from xai_aml.explanation_quality import bootstrap_ci  # noqa: E402
from xai_aml.guidance import TOLERANCE  # noqa: E402
from xai_aml.neo4j_store import Neo4jStore  # noqa: E402

STRATEGIES = ["E1", "E2", "E3", "G-structure", "E5", "G-complète", "G*"]
CURVES = ["E1", "E2", "E3", "G-structure"]


def ci_text(stat, digits=2):
    if stat is None:
        return "—"
    return (f"{fmt(stat['mean'], digits)} [{fmt(stat['low'], digits)} ; "
            f"{fmt(stat['high'], digits)}]")


# --- 6b. Local decoys ------------------------------------------------------------------

def level_rows(frame, models):
    """Report metrics by model, decoy kind and level, and explanation strategy."""
    out, lines = {}, ["| Model | Decoys | Level | Strategy | n | Context decoys "
                      "| Fid+ | Fixed-feature J | Full J | Cites a decoy | Recall | Jaccard vs. level zero "
                      "| Non-unique |", "|" + "---|" * 13]
    zero = frame[frame.kind == "aucun"]
    for model in models:
        for kind in ("chemins", "bruit"):
            for level in sorted(frame.level.unique()):
                part = zero if level == 0 else frame[(frame.kind == kind) & (frame.level == level)]
                for strategy in STRATEGIES:
                    rows = part[(part.model == model) & (part.strategy == strategy)]
                    if rows.empty:
                        continue
                    visible = rows[rows.mates_context.fillna(0) > 0]
                    s = {"n": len(rows), "decoys_context": share(rows.decoys_in_context),
                         "fid_plus": share(rows.fid_plus_logit), "gain_fixed": share(rows.gain_fixed),
                         "gain": share(rows.gain),
                         "cites_decoy": share((rows.decoys_in_explanation > 0).astype(float)),
                         "recall": share(visible.recall.dropna()),
                         "jaccard": share(rows.jaccard_level0),
                         "non_unique": share(rows.non_unique.dropna().astype(float))
                         if strategy == "G-structure" else np.nan}
                    out[f"{model}:{kind}:{level}:{strategy}"] = s
                    lines.append(
                        f"| {model} | {display_name(kind)} | {level:.0%} | {display_name(strategy)} | {s['n']} "
                        f"| {fmt(s['decoys_context'], 1)} | {fmt(s['fid_plus'], 2)} "
                        f"| {fmt(s['gain_fixed'], 2)} | {fmt(s['gain'], 2)} "
                        f"| {fmt(s['cites_decoy'], 2)} | {fmt(s['recall'], 2)} "
                        f"| {fmt(s['jaccard'], 2)} | {fmt(s['non_unique'], 2)} |")
    return out, lines


def prediction_shift(frame, models):
    """Measure log-odds changes and alert decisions at the frozen threshold by level."""
    base = frame[(frame.strategy == "E5") & (frame.kind == "aucun")].set_index(["model", "tx_id"])
    out, lines = {}, ["| Model | Decoys | Level | Mean score change (log-odds) "
                      "| Alerts lost | Alerts gained |", "|---|---|---|---|---|---|"]
    for model in models:
        for kind in ("chemins", "bruit"):
            for level in sorted(frame.level[frame.level > 0].unique()):
                rows = frame[(frame.model == model) & (frame.strategy == "E5")
                             & (frame.kind == kind) & (frame.level == level)].set_index(
                                 ["model", "tx_id"])
                ref = base.loc[rows.index]
                shift = (rows.logit_original - ref.logit_original).mean()
                lost = (ref.detected & ~rows.detected).sum()
                gained = (~ref.detected & rows.detected).sum()
                out[f"{model}:{kind}:{level}"] = {"shift": float(shift), "lost": int(lost),
                                                  "gained": int(gained),
                                                  "detected": int(ref.detected.sum())}
                lines.append(f"| {model} | {display_name(kind)} | {level:.0%} | {shift:+.3f} "
                             f"| {lost} / {int(ref.detected.sum())} | {gained} |")
    return out, lines


def j6(frame, models, top, repeats, seed):
    """Evaluate J6 for G-structure at k = 5 where an alternative path is possible."""
    rng = np.random.default_rng(seed)
    result, lines = {}, ["| Model | Metric | Value | 95% CI | n |", "|---|---|---|---|---|"]
    met = False
    for model in models:
        g = frame[(frame.model == model) & (frame.strategy == "G-structure") & frame.path_possible]
        zero = g[g.kind == "aucun"].set_index("tx_id")
        paths = g[(g.kind == "chemins") & (g.level == top)].set_index("tx_id")
        noise = g[(g.kind == "bruit") & (g.level == top)].set_index("tx_id")
        common = zero.index.intersection(paths.index).intersection(noise.index)
        d_paths = (paths.fid_plus_logit - zero.fid_plus_logit).loc[common].to_numpy()
        d_noise = (noise.fid_plus_logit - zero.fid_plus_logit).loc[common].to_numpy()
        stats = {"ΔFid+ chemins": bootstrap_ci(d_paths, repeats, rng),
                 "ΔFid+ bruit": bootstrap_ci(d_noise, repeats, rng),
                 "ΔFid+ chemins − bruit": bootstrap_ci(d_paths - d_noise, repeats, rng)}
        nu0 = zero.non_unique.loc[common].astype(float).to_numpy()
        nu1 = paths.non_unique.loc[common].astype(float).to_numpy()
        stats["non unique, niveau 0"] = bootstrap_ci(nu0, repeats, rng)
        stats[f"non unique, chemins {top:.0%}"] = bootstrap_ci(nu1, repeats, rng)
        stats["Δ non unique"] = bootstrap_ci(nu1 - nu0, repeats, rng)
        ok = (stats["ΔFid+ chemins"]["high"] < 0 and stats["ΔFid+ chemins − bruit"]["high"] < 0
              and stats["Δ non unique"]["mean"] > 0)
        met |= ok
        result[model] = {**stats, "met": ok}
        for name, stat in stats.items():
            lines.append(f"| {model} | {display_name(name)} | {fmt(stat['mean'], 3)} "
                         f"| [{fmt(stat['low'], 3)} ; {fmt(stat['high'], 3)}] | {stat['n']} |")
    return result, met, lines


def plot_levels(points, models, levels, path):
    """Plot Fid+ by decoy level, with rows for models and columns for paths and noise."""
    fig, axes = plt.subplots(len(models), 2, figsize=(7.0, 2.6 * len(models)), squeeze=False,
                             facecolor=SURFACE, sharey="row")
    x = np.arange(len(levels))
    for i, model in enumerate(models):
        for j, kind in enumerate(("chemins", "bruit")):
            ax = axes[i][j]
            style(ax)
            for strategy in CURVES:
                y = np.array([points.get(f"{model}:{kind}:{lv}:{strategy}", {}).get("fid_plus",
                                                                                     np.nan)
                              for lv in levels], dtype=float)
                if np.isnan(y).all():
                    continue
                ax.plot(x, y, color=COLORS[strategy], linewidth=2, marker=MARKERS[strategy],
                        markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5,
                        solid_capstyle="round", label=display_name(strategy))
            ax.axhline(0, color=GRID, linewidth=1)
            ax.set_xticks(x, [f"{lv:.0%}" for lv in levels])
            ax.set_title(f"{model} — {display_name(kind)} decoys", fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("Fid+ (log-odds)", fontsize=8, color="#52514e")
            if i == len(models) - 1:
                ax.set_xlabel("Decoys (% of context)", fontsize=8,
                              color="#52514e")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, frameon=False, ncol=2, labelcolor="#52514e")
    fig.suptitle("Explanation necessity by decoy level (k = 5, alternative paths possible)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_redundancy(points, models, levels, path):
    """Plot the non-unique G-structure share with solid paths and dashed noise."""
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.6), squeeze=False,
                             facecolor=SURFACE, sharey=True)
    x = np.arange(len(levels))
    for j, model in enumerate(models):
        ax = axes[0][j]
        style(ax)
        for kind, dash in (("chemins", "-"), ("bruit", "--")):
            y = np.array([points.get(f"{model}:{kind}:{lv}:G-structure", {}).get("non_unique",
                                                                                 np.nan)
                          for lv in levels], dtype=float)
            ax.plot(x, y, color=COLORS["G-structure"], linestyle=dash, linewidth=2,
                    marker=MARKERS["G-structure"], markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=f"{display_name(kind)} decoys")
            ax.annotate(display_name(kind), (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color="#52514e", va="center")
        ax.set_xticks(x, [f"{lv:.0%}" for lv in levels])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(model, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Decoys (% of context)", fontsize=8, color="#52514e")
        if j == 0:
            ax.set_ylabel("Non-unique explanations", fontsize=8, color="#52514e")
            ax.legend(fontsize=7, frameon=False, labelcolor="#52514e")
    fig.suptitle("G-structure redundancy by decoy level (alternative paths possible)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def report_6b(config_path):
    config = load_config(config_path)
    out = ROOT / config["output"]
    run = json.loads((out / "run.json").read_text())
    frame = with_e3_mean(pd.read_parquet(out / "explanations.parquet"),
                         ("model", "tx_id", "budget", "kind", "level"))
    models = list(config["models"])
    levels = [0.0, *config["decoys"]["levels"]]
    main = frame[frame.path_possible]
    points, level_lines = level_rows(main, models)
    others, other_lines = level_rows(frame[~frame.path_possible], models)
    shift, shift_lines = prediction_shift(frame, models)
    milestone, met, j6_lines = j6(frame, models, max(levels), config["explanation"]["bootstrap"],
                                  config["seed"])
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plot_levels(points, models, levels, figures / "fid_plus_decoys.png")
    plot_redundancy(points, models, levels, figures / "redundancy_decoys.png")
    cost = {name: {key: level[key] for key in ("decoys", "neighbourhood_transactions",
                                               "units_seconds", "cypher_seconds",
                                               "explanation_seconds", "context_edges_max")}
            for name, level in run["levels"].items()}
    report = {"cohort": run["cohort"], "possible": run["targets_with_possible_decoys"],
              "levels": points, "levels_without_path": others, "prediction_shift": shift,
              "milestone_j6": {"met": met, "models": milestone}, "cost": cost,
              "checks": run["checks"]}
    write_json(out / "structure.json", clean(report))
    cost_lines = ["| Graph | Decoys | Transactions in the local graph | E1 (s) | E2 (s) "
                  "| Units (s) | Max context | Explanation (s) |", "|---|---|---|---|---|---|---|---|"]
    for name, c in cost.items():
        cy = c["cypher_seconds"]["5"]
        cost_lines.append(f"| {name} | {c['decoys']} | {c['neighbourhood_transactions']} "
                          f"| {cy['E1']:.3f} | {cy['E2']:.3f} | {c['units_seconds']:.3f} "
                          f"| {c['context_edges_max']} | {c['explanation_seconds']:.0f} |")
    n_paths = int(frame[frame.kind == "aucun"].drop_duplicates(["model", "tx_id"])
                  .groupby("model").path_possible.sum().iloc[0])
    text = [
        f"Iteration 5 includes {run['cohort']['targets']} targets. An alternative path is "
        f"possible for {n_paths} (u has prior incoming transfers). Eligible targets by "
        f"decoy kind: { {display_name(name): n for name, n in run['targets_with_possible_decoys'].items()} }.", "",
        "## Frozen model scores by decoy condition", "", *shift_lines, "",
        "## k = 5 on targets with a possible alternative path", "",
        "Fid+ and J are in log-odds. E3 averages both seeds. An explanation is non-unique when "
        "the disjoint G-structure alternative achieves 90% of the first explanation's gain.",
        "", *level_lines, "",
        f"## Milestone J6 (H3) : {'met' if met else 'unmet'}", "", *j6_lines, "",
        "## k = 5 on targets without an alternative path", "", *other_lines, "",
        "## Cost by graph", "", *cost_lines, "",
        "Figures `figures/fid_plus_decoys.png`, `figures/redundancy_decoys.png`.",
    ]
    (out / "structure.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


# --- 6a. Compare the two windows --------------------------------------------------------------------

GRAPH_QUERY = """
MATCH (t:Transaction {dataset_id: $dataset})
WITH count(t) AS transactions, sum(t.label) AS positives,
     sum(CASE WHEN t.split = 'test' THEN 1 ELSE 0 END) AS test,
     sum(CASE WHEN t.split = 'test' THEN t.label ELSE 0 END) AS test_positives
RETURN transactions, positives, test, test_positives,
       COUNT { (a:Account {dataset_id: $dataset}) } AS accounts
"""


def graph_profile(store, dataset_id, descriptors, explanations, coverage):
    row = store.query(GRAPH_QUERY, dataset=dataset_id)[0]
    cohort = explanations.drop_duplicates("tx_id")
    positives = cohort[cohort.label == 1]
    d = descriptors.loc[positives.tx_id]
    return {**row, "transactions_per_account": row["transactions"] / row["accounts"],
            "prevalence": row["positives"] / row["transactions"],
            "test_prevalence": row["test_positives"] / row["test"],
            "cohort_positives": len(positives),
            "context_median": float(cohort.n_candidates.median()),
            "context_p90": float(cohort.n_candidates.quantile(0.9)),
            "new_relation": float((d.parallel == 0).mean()),
            "new_sender": float((d.src_in + d.src_out == 0).mean()),
            "test_excluded_large_context": coverage["excluded_large_context"] / coverage["requested"],
            "test_positives_excluded": coverage["excluded_positive"]}


def window_explanations(frame, models):
    """Summarize k = 5 explanations for positives with more than five context candidates."""
    main = frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)]
    out = {}
    for model in models:
        for strategy in STRATEGIES:
            rows = main[(main.model == model) & (main.strategy == strategy)
                        & ((main.budget == 5) | (main.strategy == "G*"))]
            if rows.empty:
                continue
            visible = rows[rows.mates_context.fillna(0) > 0]
            out[f"{model}:{strategy}"] = {
                "n": len(rows), "fid_plus": share(rows.fid_plus_logit),
                "gain_fixed": share(rows.gain_fixed), "gain": share(rows.gain),
                "size": share(rows["size"]), "recall": share(visible.recall.dropna()),
                "precision": share(visible.precision.dropna()), "n_visible": len(visible),
                "median_ms": 1000 * float(rows.seconds.median())}
    return out


def replication(models_json, frame, effect, models, repeats, seed):
    """Evaluate R1–R7 for a window.

    effect is full-context log-odds minus target-only log-odds for each model.
    Negative values mean context lowers suspicion.
    """
    s = models_json["summary"]
    ap = {name: s[name]["AP test"] for name in s}
    r = {}
    floor = max(ap["M0 règles"]["mean"], ap["Aléatoire"]["mean"])
    r["R1"] = all(ap[n]["mean"] - ap[n]["std"] > floor
                  for n in ("M1 attributs + graphe", "M2 Multi-GIN"))
    r["R2"] = ap["M2 cible seule"]["mean"] < ap["M2 Multi-GIN"]["mean"]
    e5 = frame[(frame.strategy == "E5") & (frame.budget == 1) & (frame.cohort == "blanchiment")
               & frame.detected]
    top = {m: share(e5[e5.model == m].attributes.map(lambda a: a[0] == "format")
                    .astype(float)) for m in models}
    r["R3"] = all(v > 0.5 for v in top.values())
    table = window_explanations(frame, models)
    r["R4"] = all(table[f"{m}:E1"]["recall"] >= max(table[f"{m}:{s}"]["recall"]
                                                    for s in ("E2", "E3", "G-structure")
                                                    if f"{m}:{s}" in table)
                  for m in models)
    main = frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)]
    j5, met, _ = j5_milestone(main, models, repeats, seed)
    r["R5"] = met
    r["R6"] = all(table[f"{m}:G-complète"]["recall"] < table[f"{m}:E1"]["recall"]
                  for m in models)
    m2 = next(m for m in models if m == "M2")
    exculpatory = float((effect[m2] < -TOLERANCE).mean())
    r["R7"] = exculpatory > 0.5
    detail = {"ap_test": ap, "format_first": top, "j5": j5,
              "m2_context_exculpatory": exculpatory}
    return r, detail, table


def report_6a(window_path, reference_path):
    windows = {"week-end": load_config(reference_path), "jours ouvrés": load_config(window_path)}
    profiles, criteria, details, tables, fid = {}, {}, {}, {}, {}
    rng = np.random.default_rng(42)
    with Neo4jStore() as store:
        for name, config in windows.items():
            if name == "week-end":
                frame = pd.read_parquet(ROOT / "outputs/iter5/explanations.parquet")
                descriptors = pd.read_parquet(ROOT / "outputs/iter3/descriptors.parquet")
                models_json = json.loads((ROOT / "outputs/iter3/models.json").read_text())
                e5 = pd.read_parquet(ROOT / "outputs/iter4/explanations.parquet")
                e5 = e5[e5.strategy == "E5"]
                effect = {m: e5[e5.model == m].structure_drop_logit.to_numpy()
                          for m in config["models"]}
                m2_run = config["models"]["M2"]["run"]
                dataset = json.loads((ROOT / "outputs/iter5/run.json").read_text())["dataset_id"]
            else:
                out = ROOT / config["output"]
                frame = pd.read_parquet(out / "explanations.parquet")
                descriptors = pd.read_parquet(out / "descriptors.parquet")
                models_json = json.loads((out / "models.json").read_text())
                run = json.loads((out / "run.json").read_text())
                k = frame.drop_duplicates(["model", "tx_id"])
                effect = {m: (k[k.model == m].logit_original
                              - k[k.model == m].logit_target_only).to_numpy()
                          for m in config["models"]}
                m2_run = run["models"]["M2"]["run"]
                dataset = run["dataset_id"]
            coverage = json.loads((ROOT / m2_run / "training.json").read_text())["coverage"]["test"]
            profiles[name] = graph_profile(store, dataset, descriptors.set_index("tx_id"),
                                           frame, coverage)
            frame = with_e3_mean(frame)
            models = list(config["models"])
            criteria[name], details[name], tables[name] = replication(
                models_json, frame, effect, models, 1000, 42)
            main = frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)
                         & (frame.budget == 5)]
            fid[name] = {f"{m}:{s}": bootstrap_ci(
                main[(main.model == m) & (main.strategy == s)].fid_plus_logit.to_numpy(),
                1000, rng) for m in models for s in ("E1", "G-structure")}
    keys = [("transactions", "Transactions", 0), ("accounts", "Comptes", 0),
            ("transactions_per_account", "Transactions per account", 2),
            ("prevalence", "Window prevalence", 4), ("test_prevalence", "Test prevalence", 4),
            ("cohort_positives", "Explained laundering cases", 0),
            ("context_median", "Median strict context (cohort)", 0),
            ("context_p90", "Strict context, 90th percentile", 0),
            ("test_excluded_large_context", "Excluded test targets (> 1,000 edges)", 3),
            ("test_positives_excluded", "Excluded test laundering cases", 0),
            ("new_relation", "Laundering with a new relationship", 2),
            ("new_sender", "Laundering with a sender without history", 2)]
    names = list(windows)
    lines = ["| Characteristic | " + " | ".join(map(display_name, names)) + " |", "|---|" + "---:|" * len(names)]
    for key, label, digits in keys:
        lines.append(f"| {label} | " + " | ".join(
            f"{profiles[n][key]:,.{digits}f}".replace(",", " ") for n in names) + " |")
    ap_lines = ["| Model | " + " | ".join(map(display_name, names)) + " |", "|---|" + "---:|" * len(names)]
    for model in ("Aléatoire", "M0 règles", "M1 attributs + graphe", "M2 Multi-GIN",
                  "M2 cible seule"):
        cells = []
        for n in names:
            stat = details[n]["ap_test"][model]
            spread = "" if stat["std"] is None else f" ± {stat['std']:.3f}"
            cells.append(f"{stat['mean']:.3f}{spread}")
        ap_lines.append(f"| {display_name(model)} | " + " | ".join(cells) + " |")
    exp_lines = ["| Window | Model | Strategy | n | Fid+ | Fixed-feature J | Full J | Items "
                 "| Recall | Precision | Time (ms) |", "|" + "---|" * 11]
    for n in names:
        for key, s in tables[n].items():
            model, strategy = key.split(":")
            exp_lines.append(f"| {display_name(n)} | {model} | {display_name(strategy)} | {s['n']} | {fmt(s['fid_plus'], 2)} "
                             f"| {fmt(s['gain_fixed'], 2)} | {fmt(s['gain'], 2)} "
                             f"| {fmt(s['size'], 1)} | {fmt(s['recall'], 2)} "
                             f"| {fmt(s['precision'], 2)} | {fmt(s['median_ms'], 0)} |")
    labels = {"R1": "M1 and M2 beat M0 and random (test AP, mean minus SD)",
              "R2": "M2 uses context (target-only AP < full AP)",
              "R3": "E5 selects format first for most true alerts",
              "R4": "E1 has the highest structural recall at k = 5",
              "R5": "J5: G-full minus E1+E5 has a positive CI and takes under 1 s",
              "R6": "G-full recovers less of the pattern than E1",
              "R7": "M2 context lowers suspicion for most targets"}
    rep_lines = ["| Criterion | " + " | ".join(map(display_name, names)) + " |", "|---|" + "---|" * len(names)]
    for key, label in labels.items():
        rep_lines.append(f"| {key}. {label} | " + " | ".join(
            "yes" if criteria[n][key] else "no" for n in names) + " |")
    fid_lines = ["| Model | Strategy | " + " | ".join(map(display_name, names)) + " |", "|---|---|" + "---|" * len(names)]
    for key in fid[names[0]]:
        model, strategy = key.split(":")
        fid_lines.append(f"| {model} | {display_name(strategy)} | " + " | ".join(ci_text(fid[n][key])
                                                                     for n in names) + " |")
    out = ROOT / windows["jours ouvrés"]["output"]
    write_json(out / "windows.json", clean({"profiles": profiles, "criteria": criteria,
                                            "details": details, "explanations": tables,
                                            "fid_plus": fid}))
    text = ["## Graph characteristics (Cypher)", "", *lines, "",
            "## Model performance (test AP over three seeds)", "", *ap_lines, "",
            "## Replication criteria", "", *rep_lines, "",
            "## Explanations at k = 5 (laundering, context > 5)", "", *exp_lines, "",
            "## Fid+ at k = 5 (log-odds, unpaired CI)", "", *fid_lines, "",
            f"Share of true alerts for which E5 selects format first: "
            f"{ {display_name(n): {m: round(v, 2) for m, v in details[n]['format_first'].items()} for n in names} }.",
            f"Share of targets where M2 context lowers suspicion: "
            f"{ {display_name(n): round(details[n]['m2_context_exculpatory'], 2) for n in names} }."]
    (out / "windows.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["6a", "6b"], required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--reference", default="configs/iter5.yaml")
    args = parser.parse_args()
    if args.part == "6b":
        report_6b(args.config or "configs/iter6b.yaml")
    else:
        report_6a(args.config or "configs/iter6a.yaml", args.reference)


if __name__ == "__main__":
    main()
