"""Train and evaluate a local explanation selection rule.

Fit two trees of depth at most three for each model. Predict whether
context raises suspicion, then choose between E1 neighbors and E2 paths
by fixed-feature J at k = 5. Use repeated cross-validation on the weekend
and compare against the majority label, always E1, always E2, an oracle,
and G-structure. Evaluate weekday transfer when the data is available.
"""

import argparse
import time

import numpy as np
import pandas as pd
from explanation_report import display_name

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.explanation_quality import bootstrap_ci
from xai_aml.guidance import (FEATURES, bootstrap_balanced, case_table, chosen_values,
                              describe, fit_rule, learnable, out_of_fold)


def load_cases(source, budget):
    explanations = pd.read_parquet(ROOT / source["explanations"])
    descriptors = pd.read_parquet(ROOT / source["descriptors"]).set_index("tx_id")
    target_only = None
    if "target_only" in source:
        # Subtract the context removal drop from full log-odds to get the target-only score.
        e5 = pd.read_parquet(ROOT / source["target_only"])
        e5 = e5[e5.strategy == "E5"].set_index(["model", "tx_id"])
        target_only = e5.logit_original - e5.structure_drop_logit
    return case_table(explanations, descriptors, budget, target_only)


def ci(values, cfg, rng):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return bootstrap_ci(values, cfg["bootstrap"], rng) if len(values) else None


def question_one(cases, cfg, seed, rng):
    labels = cases.incriminates.to_numpy()
    out = {"targets": len(labels), "incriminating_share": float(labels.mean())}
    if not learnable(labels, cfg):
        return {**out, "learnable": False}, None
    predictions = out_of_fold(cases[FEATURES], labels, cfg, seed)
    correct = (predictions == labels[:, None]).mean(axis=1)
    return {**out, "learnable": True,
            "balanced_accuracy": bootstrap_balanced(labels, correct, cfg["bootstrap"], rng),
            "majority_balanced_accuracy": 0.5,
            "cited_share": float(predictions.mean())}, predictions.mean(axis=1)


def question_two(cases, cfg, seed, rng):
    sub = cases[(cases.incriminates == 1) & cases.J_E1.notna()]
    labels = sub.best_structure.to_numpy()
    out = {"targets": len(sub), "E2_share": float((labels == "E2").mean()) if len(sub) else None}
    if not learnable(labels, cfg):
        return {**out, "learnable": False}
    predictions = out_of_fold(sub[FEATURES], labels, cfg, seed)
    correct = (predictions == labels[:, None]).mean(axis=1)
    gains = sub[["J_E1", "J_E2"]].set_axis(["E1", "E2"], axis=1)
    rule = chosen_values(predictions, gains)
    with_mates = (sub.mates_context > 0).to_numpy()
    recalls = sub[["recall_E1", "recall_E2"]].set_axis(["E1", "E2"], axis=1)
    rule_recall = chosen_values(predictions[with_mates], recalls[with_mates])
    return {**out, "learnable": True,
            "balanced_accuracy": bootstrap_balanced(labels, correct, cfg["bootstrap"], rng),
            "E2_chosen_share": float((predictions == "E2").mean()),
            "J": {"rule": ci(rule, cfg, rng), "E1": ci(gains.E1, cfg, rng),
                  "E2": ci(gains.E2, cfg, rng), "oracle": ci(gains.max(axis=1), cfg, rng),
                  "G-structure": ci(sub["J_G-structure"], cfg, rng)},
            "J_difference": {"rule - E1": ci(rule - gains.E1, cfg, rng),
                             "rule - E2": ci(rule - gains.E2, cfg, rng),
                             "oracle - rule": ci(gains.max(axis=1) - rule, cfg, rng),
                             "G-structure - rule": ci(sub["J_G-structure"] - rule, cfg, rng)},
            "recall": {"targets": int(with_mates.sum()), "rule": ci(rule_recall, cfg, rng),
                       "E1": ci(recalls.E1[with_mates], cfg, rng),
                       "rule - E1": ci(rule_recall - recalls.E1[with_mates].to_numpy(), cfg,
                                       rng)}}


def neighbourhood_correctness(cases, vote, cfg, rng):
    """Compare E1 correctness by measured or predicted effect of context."""
    mask = (cases.mates_context > 0) & cases.recall_E1.notna()
    out = {}
    for name, split in (("mesuré", cases.incriminates == 1),
                        ("règle", pd.Series(vote > 0.5, index=cases.index)
                         if vote is not None else None)):
        if split is None:
            continue
        out[name] = {"incrimine": ci(cases.recall_E1[mask & split], cfg, rng),
                     "à décharge": ci(cases.recall_E1[mask & ~split], cfg, rng)}
    return out


def transfer(train, test, cfg, seed, rng):
    """Fit trees on all of train and apply them to test from a different window."""
    out = {}
    if learnable(train.incriminates, cfg):
        model = fit_rule(train, "incriminates", cfg, seed)
        predicted = model.predict(test[FEATURES].to_numpy(dtype=float))
        labels = test.incriminates.to_numpy()
        out["question 1"] = {"targets": len(test),
                             "incriminating_share": float(labels.mean()),
                             "balanced_accuracy": bootstrap_balanced(
                                 labels, predicted == labels, cfg["bootstrap"], rng)}
    sub_train = train[(train.incriminates == 1) & train.J_E1.notna()]
    sub_test = test[(test.incriminates == 1) & test.J_E1.notna()]
    if learnable(sub_train.best_structure, cfg) and len(sub_test):
        model = fit_rule(sub_train, "best_structure", cfg, seed)
        predicted = model.predict(sub_test[FEATURES].to_numpy(dtype=float))
        gains = sub_test[["J_E1", "J_E2"]].set_axis(["E1", "E2"], axis=1)
        rule = chosen_values(predicted[:, None], gains)
        out["question 2"] = {"targets": len(sub_test),
                             "rule - E1": ci(rule - gains.E1, cfg, rng),
                             "oracle - rule": ci(gains.max(axis=1) - rule, cfg, rng)}
    return out


def fmt(stat, digits=2, count=False):
    if stat is None:
        return "—"
    text = f"{stat['mean']:.{digits}f} [{stat['low']:.{digits}f} ; {stat['high']:.{digits}f}]"
    return f"{text} (n = {stat['n']})" if count else text


def markdown(report):
    lines = ["# Explanation selection rule (iteration 6c)", ""]
    for window, models in report["windows"].items():
        lines += [f"## {display_name(window)}", ""]
        for model, r in models.items():
            q1, q2 = r["question 1"], r["question 2"]
            lines += [f"### {model}", "",
                      f"- Question 1 (show transactions?) covers {q1['targets']} targets. Context "
                      f"raises suspicion in {q1['incriminating_share']:.0%}."]
            if q1["learnable"]:
                lines.append(f"  Out-of-fold balanced accuracy: {fmt(q1['balanced_accuracy'])}"
                             " (majority class baseline: 0.5).")
            else:
                lines.append("  Too few targets in one class to fit a rule.")
            lines.append(f"- Question 2 (neighbors or paths?) covers {q2['targets']} targets.")
            if q2.get("learnable"):
                lines += [f"  E2 is better in {q2['E2_share']:.0%} of cases. Balanced "
                          f"accuracy is {fmt(q2['balanced_accuracy'])}.", "",
                          "| Strategy | Fixed-feature J |", "|---|---:|"]
                lines += [f"| {display_name(name)} | {fmt(stat)} |" for name, stat in q2["J"].items()]
                lines += ["", "| Difference | J |", "|---|---:|"]
                lines += [f"| {display_name(name)} | {fmt(stat)} |" for name, stat in q2["J_difference"].items()]
                rc = q2["recall"]
                lines += ["", f"Pattern recall ({rc['targets']} targets with a visible pattern member) :"
                          f" rule {fmt(rc['rule'])}, E1 {fmt(rc['E1'])}, difference "
                          f"{fmt(rc['rule - E1'])}."]
            else:
                lines.append("  Too few targets in one class to fit a rule.")
            for name, split in r["neighbourhood_correctness"].items():
                lines.append(f"- E1 recall ({display_name(name)}): context raises suspicion "
                             f"{fmt(split['incrimine'], count=True)}, lowers suspicion "
                             f"{fmt(split['à décharge'], count=True)}.")
            for question, text in r["trees"].items():
                lines += ["", f"Tree for {display_name(question)}", "", "```", text.rstrip(), "```"]
            lines.append("")
    if report.get("transfer"):
        lines += ["## Transfer from weekend training to weekday evaluation", ""]
        for model, r in report["transfer"].items():
            if "question 1" in r:
                lines.append(f"- {model}, question 1, balanced accuracy "
                             f"{fmt(r['question 1']['balanced_accuracy'])} across "
                             f"{r['question 1']['targets']} targets.")
            if "question 2" in r:
                lines.append(f"- {model}, question 2, rule J minus E1 "
                             f"{fmt(r['question 2']['rule - E1'])}, oracle minus rule "
                             f"{fmt(r['question 2']['oracle - rule'])}.")
    lines += ["", f"Tree prediction takes {report['cost']['tree_microseconds']:.0f} µs. "
              f"Median G-structure cost: {1000 * report['cost']['G-structure_seconds']:.0f} ms."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter6c.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, seed = config["rule"], config["seed"]
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    available = {name: source for name, source in config["sources"].items()
                 if (ROOT / source["explanations"]).exists()}
    cases = {name: load_cases(source, cfg["budget"]) for name, source in available.items()}
    report, tables = {"windows": {}, "transfer": {}}, []
    for window, table in cases.items():
        report["windows"][window] = {}
        for model, part in table.groupby(level="model", sort=False):
            q1, vote = question_one(part, cfg, seed, rng)
            q2 = question_two(part, cfg, seed, rng)
            trees = {}
            if q1["learnable"]:
                trees["citer la structure"] = describe(fit_rule(part, "incriminates", cfg, seed),
                                                       FEATURES)
            sub = part[(part.incriminates == 1) & part.J_E1.notna()]
            if q2.get("learnable"):
                trees["voisins ou chemins"] = describe(fit_rule(sub, "best_structure", cfg,
                                                                seed), FEATURES)
            report["windows"][window][model] = {
                "question 1": q1, "question 2": q2, "trees": trees,
                "neighbourhood_correctness": neighbourhood_correctness(part, vote, cfg, rng)}
            tables.append(part.assign(window=window,
                                      vote_cite=np.nan if vote is None else vote))
    train = cases[config["train_on"]]
    for window, table in cases.items():
        if window == config["train_on"]:
            continue
        for model in table.index.get_level_values("model").unique():
            report["transfer"][model] = transfer(train.xs(model, drop_level=False),
                                                 table.xs(model, drop_level=False), cfg, seed,
                                                 rng)
    model = fit_rule(train.xs(next(iter(train.index.get_level_values("model"))),
                              drop_level=False), "incriminates", cfg, seed)
    row = train[FEATURES].to_numpy(dtype=float)[:1]
    started = time.perf_counter()
    for _ in range(1000):
        model.predict(row)
    report["cost"] = {"tree_microseconds": (time.perf_counter() - started) * 1000,
                      "G-structure_seconds": float(train["seconds_G-structure"].median())}
    report["windows_missing"] = sorted(set(config["sources"]) - set(available))
    pd.concat(tables).reset_index().to_parquet(out / "cases.parquet", index=False)
    write_json(out / "guidance.json", report)
    (out / "guidance.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
