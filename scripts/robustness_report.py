"""Report robustness of the predefined iteration 4–6 conclusions.

At k = 5 on positives with more than five context candidates, C1 compares
E5 Fid+ to structural strategies, C2 compares E1 with a random control for
M1, C3 checks whether removing E1 raises M2 scores, C4 compares full J
of G-full and E1+E5, C5 compares their recall to E1, and C6 checks J6
under decoys. Robust fidelity (7a) covers C1–C4 plus the strategy
ranking, model seeds (7b) cover C1–C5, and decoy draws (7c) cover C6.
J7 tolerates one failed conclusion per variant and requires that the
robust fidelity ranking be preserved.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from budget_report import COLORS, INK, MARKERS, SURFACE, style, with_e3_mean  # noqa: E402
from explanation_report import clean, display_name, fmt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from structure_report import j6  # noqa: E402

from xai_aml.common import ROOT, load_config, write_json  # noqa: E402
from xai_aml.explanation_quality import bootstrap_ci  # noqa: E402

STRUCTURAL = ["E1", "E2", "E3", "G-structure"]
RANKED = ["E0", "E1", "E2", "E3", "E5", "E1+E5", "G-structure", "G-complète", "G*"]
COLORS = {**COLORS, "E0": COLORS["E0"], "G*": "#52514e"}
MARKERS = {**MARKERS, "G*": "h"}


def main_stratum(frame):
    return frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)]


def conclusions(frame, models, prefix, repeats, rng, with_recall=True):
    """Evaluate C1–C5 using either classical or robust metric columns."""
    main = main_stratum(frame)
    k5 = main[(main.budget == 5) | (main.strategy == "G*")]

    def col(name):
        return f"{prefix}{name}"

    def values(model, strategy, name):
        rows = k5[(k5.model == model) & (k5.strategy == strategy)].set_index("tx_id")
        return rows[col(name)]

    out = {}
    for model in models:
        e5 = values(model, "E5", "fid_plus_logit").mean()
        structural = {s: values(model, s, "fid_plus_logit").mean() for s in STRUCTURAL
                      if not values(model, s, "fid_plus_logit").empty}
        out[f"{model}:C1"] = {"ok": bool(all(e5 > v for v in structural.values())),
                              "E5": e5, **structural}
        e1 = values(model, "E1", "fid_plus_logit")
        witness = values(model, "E1", "random_fid_plus_logit")
        diff = bootstrap_ci((e1 - witness).to_numpy(), repeats, rng)
        if model == "M1":
            out[f"{model}:C2"] = {"ok": diff["low"] > 0, **diff}
        if model == "M2":
            out[f"{model}:C3"] = {"ok": bool(e1.mean() < 0), "mean": float(e1.mean())}
        a, b = values(model, "G-complète", "gain"), values(model, "E1+E5", "gain")
        common = a.index.intersection(b.index)
        j5 = bootstrap_ci((a.loc[common] - b.loc[common]).to_numpy(), repeats, rng)
        out[f"{model}:C4"] = {"ok": j5["low"] > 0, **j5}
        if with_recall:
            visible = k5[(k5.model == model) & (k5.mates_context.fillna(0) > 0)]
            recall = visible.groupby("strategy").recall.mean()
            out[f"{model}:C5"] = {"ok": bool(recall["G-complète"] < recall["E1"]),
                                  "G-complète": float(recall["G-complète"]),
                                  "E1": float(recall["E1"])}
    return out


def ranking(frame, models, prefix):
    """Calculate mean full J by strategy and Spearman correlation between both rankings."""
    k5 = main_stratum(frame)
    out = {}
    for model in models:
        part = k5[k5.model == model]
        means = part.groupby("strategy")[[f"classical_{prefix}", f"robust_{prefix}"]].mean()
        means = means.loc[[s for s in RANKED if s in means.index]]
        rho = spearmanr(means.iloc[:, 0], means.iloc[:, 1]).statistic
        out[model] = {"means": means, "spearman": float(rho)}
    return out


def plot_ranks(ranks, path):
    """Plot classical and robust full J by strategy, with one panel per model."""
    models = list(ranks)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 3.0), squeeze=False,
                             facecolor=SURFACE)
    for j, model in enumerate(models):
        ax = axes[0][j]
        style(ax)
        ax.grid(axis="x", color="#e1e0d9", linewidth=1)
        means = ranks[model]["means"]
        for strategy, (x, y) in means.iterrows():
            size = 130 if MARKERS[strategy] in ("*", "P", "X", "+") else 60
            ax.scatter(x, y, s=size, color=COLORS[strategy], marker=MARKERS[strategy],
                       edgecolors=SURFACE, linewidths=1.2, zorder=3, alpha=0.9,
                       label=display_name(strategy))
        ax.set_title(f"{model} — Spearman {ranks[model]['spearman']:.2f}", fontsize=9,
                     color=INK, loc="left")
        ax.set_xlabel("Classical full J (log-odds)", fontsize=8, color="#52514e")
        if j == 0:
            ax.set_ylabel("Robust full J", fontsize=8, color="#52514e")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=5, loc="lower center",
               labelcolor="#52514e", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Strategy rankings by classical and robust fidelity (α₁ = 0.1, "
                 "α₂ = 0.9)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def decoy_draws(paths, models, repeats, seed):
    """Compute J6 per draw and after averaging Fid+ changes per target across draws."""
    per_draw, frames = {}, {}
    for name, path in paths.items():
        frame = pd.read_parquet(ROOT / path)
        frames[name] = frame
        result, met, _ = j6(frame, models, 1.0, repeats, seed)
        per_draw[name] = {"met": met, "models": result}
    rng = np.random.default_rng(seed)
    pooled = {}
    for model in models:
        deltas = {"chemins": [], "bruit": [], "nu0": [], "nu1": []}
        for frame in frames.values():
            g = frame[(frame.model == model) & (frame.strategy == "G-structure")
                      & frame.path_possible]
            zero = g[g.kind == "aucun"].set_index("tx_id")
            for kind in ("chemins", "bruit"):
                top = g[(g.kind == kind) & (g.level == 1.0)].set_index("tx_id")
                deltas[kind].append(top.fid_plus_logit - zero.fid_plus_logit.loc[top.index])
            deltas["nu0"].append(zero.non_unique.astype(float))
            deltas["nu1"].append(g[(g.kind == "chemins") & (g.level == 1.0)]
                                 .set_index("tx_id").non_unique.astype(float))
        paths_mean = pd.concat(deltas["chemins"], axis=1).mean(axis=1)
        noise_mean = pd.concat(deltas["bruit"], axis=1).mean(axis=1)
        nu = (pd.concat(deltas["nu1"], axis=1).mean(axis=1)
              - pd.concat(deltas["nu0"], axis=1).mean(axis=1))
        stats = {"ΔFid+ chemins": bootstrap_ci(paths_mean.to_numpy(), repeats, rng),
                 "ΔFid+ chemins − bruit": bootstrap_ci((paths_mean - noise_mean).to_numpy(),
                                                       repeats, rng),
                 "Δ non unique": bootstrap_ci(nu.to_numpy(), repeats, rng)}
        stats["met"] = bool(stats["ΔFid+ chemins"]["high"] < 0
                            and stats["ΔFid+ chemins − bruit"]["high"] < 0
                            and stats["Δ non unique"]["mean"] > 0)
        pooled[model] = stats
    return per_draw, pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter7.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    out = ROOT / config["output"]
    repeats, seed = config["explanation"]["bootstrap"], config["seed"]
    models = list(config["models"])
    rng = np.random.default_rng(seed)

    # 7a. Robust fidelity.
    robust = with_e3_mean(pd.read_parquet(out / "robust.parquet"))
    classical = conclusions(robust, models, "classical_", repeats, rng, with_recall=False)
    robust_c = conclusions(robust, models, "robust_", repeats, rng, with_recall=False)
    ranks = ranking(robust, models, "gain")
    fixed_ranks = ranking(robust[robust.strategy.isin(["E0", *STRUCTURAL])], models,
                          "gain_fixed")
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plot_ranks({m: {"means": r["means"], "spearman": r["spearman"]} for m, r in ranks.items()},
               figures / "robust_vs_classic.png")

    # 7b. Model seeds.
    seeds = {"m2s43-m1s42 (itération 5)": "outputs/iter5/explanations.parquet"}
    for pair in config["seeds"]["pairs"]:
        label = "-".join(f"{n.lower()}s{s}" for n, s in pair.items())
        seeds[label] = f"{config['output']}/seeds/{label}/explanations.parquet"
    seed_results, key_values = {}, {}
    for label, path in seeds.items():
        frame = with_e3_mean(pd.read_parquet(ROOT / path))
        seed_results[label] = conclusions(frame, models, "", repeats, rng)
        main = main_stratum(frame)
        k5 = main[(main.budget == 5) | (main.strategy == "G*")]
        star = frame[frame.strategy == "G*"]
        values = {}
        for model in models:
            part = k5[k5.model == model]
            values[f"{model}:J5"] = seed_results[label][f"{model}:C4"]["mean"]
            values[f"{model}:rappel E1"] = seed_results[label][f"{model}:C5"]["E1"]
            values[f"{model}:rappel G-complète"] = seed_results[label][f"{model}:C5"]["G-complète"]
            values[f"{model}:G* cite le format"] = float(
                star[star.model == model].attributes.map(lambda a: "format" in list(a)).mean())
            gs = part[part.strategy == "G-structure"].set_index("tx_id").gain_fixed
            e1 = part[part.strategy == "E1"].set_index("tx_id").gain_fixed
            values[f"{model}:G-structure − E1 (J fixe)"] = float((gs - e1.loc[gs.index]).mean())
            first = frame[frame.model == model].drop_duplicates("tx_id")
            if "logit_target_only" in first:
                effect = first.logit_original - first.logit_target_only
            else:
                e5 = pd.read_parquet(ROOT / "outputs/iter4/explanations.parquet")
                effect = e5[(e5.strategy == "E5") & (e5.model == model)].structure_drop_logit
            values[f"{model}:contexte à décharge"] = float((effect < -1e-4).mean())
        key_values[label] = values

    # 7c. Decoy draws.
    draws = {"s42 (6b)": "outputs/iter6b/explanations.parquet",
             "s43": f"{config['output']}/decoys/s43/explanations.parquet",
             "s44": f"{config['output']}/decoys/s44/explanations.parquet"}
    per_draw, pooled = decoy_draws(draws, models, repeats, seed)

    # Milestone J7.
    allowed, threshold = config["milestone"]["allowed_failures"], config["milestone"]["spearman"]
    variants = {"fidélité robuste": robust_c,
                **{f"graines {k}": v for k, v in seed_results.items()
                   if not k.endswith("(itération 5)")}}
    verdict = {}
    for name, result in variants.items():
        for model in models:
            failed = [k.split(":")[1] for k, v in result.items()
                      if k.startswith(model) and not v["ok"]]
            verdict[f"{name} — {model}"] = {"failed": failed, "ok": len(failed) <= allowed}
    # A decoy draw evaluates only C6, which must hold for at least one model.
    for name, draw in per_draw.items():
        if not name.startswith("s42"):
            failed = [] if draw["met"] else ["C6"]
            verdict[f"tirage {name}"] = {"failed": failed, "ok": len(failed) <= allowed}
    spearman_ok = all(r["spearman"] >= threshold for r in ranks.values())
    met = all(v["ok"] for v in verdict.values()) and spearman_ok

    report = {"robust": {"classical": classical, "robust": robust_c,
                         "spearman_gain": {m: r["spearman"] for m, r in ranks.items()},
                         "spearman_gain_fixed": {m: r["spearman"] for m, r in
                                                 fixed_ranks.items()},
                         "means": {m: r["means"].to_dict() for m, r in ranks.items()}},
              "seeds": seed_results, "key_values": key_values,
              "decoys": {"per_draw": per_draw, "pooled": pooled},
              "milestone_j7": {"met": met, "spearman_ok": spearman_ok, "verdict": verdict}}
    write_json(out / "robustness.json", clean(report))

    names = {"C1": "C1 format is most faithful", "C2": "C2 E1 is faithful to M1",
             "C3": "C3 M2 context lowers suspicion", "C4": "C4 J5", "C5": "C5 G-full is less correct"}
    lines = ["## 7a. Classical and robust fidelity (laundering, context > 5, k = 5)", "",
             "| Model | Strategy | Classical Fid+ | Robust Fid+ | Classical full J "
             "| Robust full J | Robust control J |", "|---|---|---|---|---|---|---|"]
    main = main_stratum(robust)
    for model in models:
        part = main[main.model == model]
        for strategy in RANKED:
            rows = part[part.strategy == strategy]
            if rows.empty:
                continue
            lines.append(f"| {model} | {display_name(strategy)} | {fmt(rows.classical_fid_plus_logit.mean(), 2)} "
                         f"| {fmt(rows.robust_fid_plus_logit.mean(), 3)} "
                         f"| {fmt(rows.classical_gain.mean(), 2)} "
                         f"| {fmt(rows.robust_gain.mean(), 3)} "
                         f"| {fmt(rows.robust_random_gain.mean(), 3)} |")
    lines += ["", "Spearman rank correlation (full J, all strategies): "
              + ", ".join(f"{m} {r['spearman']:.2f}" for m, r in ranks.items())
              + " ; (fixed-feature J, structural strategies): "
              + ", ".join(f"{m} {r['spearman']:.2f}" for m, r in fixed_ranks.items()) + ".", "",
              "| Conclusion | Classical | Robust |", "|---|---|---|"]
    for key in classical:
        model, c = key.split(":")
        detail = ""
        if "mean" in robust_c[key] and "low" in robust_c[key]:
            detail = (f" ({fmt(robust_c[key]['mean'], 3)} [{fmt(robust_c[key]['low'], 3)} ; "
                      f"{fmt(robust_c[key]['high'], 3)}])")
        lines.append(f"| {model} {names[c]} | {'yes' if classical[key]['ok'] else 'no'} "
                     f"| {'yes' if robust_c[key]['ok'] else 'no'}{detail} |")
    lines += ["", "## 7b. Model seeds (classical fidelity)", "",
              "| Conclusion | " + " | ".join(label.replace("itération", "iteration") for label in seeds) + " |", "|---|" + "---|" * len(seeds)]
    for key in seed_results[next(iter(seeds))]:
        model, c = key.split(":")
        lines.append(f"| {model} {names[c]} | " + " | ".join(
            "yes" if seed_results[s][key]["ok"] else "no" for s in seeds) + " |")
    lines += ["", "| Metric | " + " | ".join(label.replace("itération", "iteration") for label in seeds) + " | Mean ± SD |",
              "|---|" + "---|" * (len(seeds) + 1)]
    for key in key_values[next(iter(seeds))]:
        vals = [key_values[s][key] for s in seeds]
        lines.append(f"| {key.replace('rappel', 'recall').replace('G-complète', 'G-full')
                           .replace('contexte à décharge', 'context lowers suspicion')} | " + " | ".join(fmt(v, 2) for v in vals)
                     + f" | {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} |")
    lines += ["", "## 7c. Decoy draws (G-structure, k = 5, alternative paths possible)", "",
              "| Draw | Model | Path ΔFid+ | Path minus noise ΔFid+ | Δ non-unique | J6 |",
              "|---|---|---|---|---|---|"]

    def ci(stat):
        return f"{fmt(stat['mean'], 3)} [{fmt(stat['low'], 3)} ; {fmt(stat['high'], 3)}]"
    for name, draw in per_draw.items():
        for model in models:
            r = draw["models"][model]
            lines.append(f"| {name} | {model} | {ci(r['ΔFid+ chemins'])} "
                         f"| {ci(r['ΔFid+ chemins − bruit'])} | {ci(r['Δ non unique'])} "
                         f"| {'yes' if r['met'] else 'no'} |")
    for model, r in pooled.items():
        lines.append(f"| Combined | {model} | {ci(r['ΔFid+ chemins'])} "
                     f"| {ci(r['ΔFid+ chemins − bruit'])} | {ci(r['Δ non unique'])} "
                     f"| {'yes' if r['met'] else 'no'} |")
    lines += ["", f"## Milestone J7 : {'met' if met else 'unmet'}", "",
              f"Robust ranking preserved (Spearman ≥ {threshold}) : "
              f"{'yes' if spearman_ok else 'no'}.", "",
              "| Variant | Conclusions that failed | Within allowance |", "|---|---|---|"]
    for name, v in verdict.items():
        lines.append(f"| {display_name(name).replace('tirage ', 'draw ').replace('graines ', 'seeds ')} | {', '.join(v['failed']) or '—'} | {'yes' if v['ok'] else 'no'} |")
    lines += ["", "Figure `figures/robust_vs_classic.png`."]
    (out / "robustness.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
