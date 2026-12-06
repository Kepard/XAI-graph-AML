"""Compare predictors on their common eligible targets.

Each run writes validation and test predictions under the output directory.
Use the targets whose M2 contexts fit, select thresholds by validation F1,
and report means and standard deviations across seeds.
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from explanation_report import display_name

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.evaluation import (choose_threshold, classification_at, pattern_breakdown,
                                recall_at_precision)
from xai_aml.patterns import PATTERN_TYPES

SPLITS = ("validation", "test")


def load_runs(folder, column):
    """Find run subdirectories containing predictions and return one entry per run."""
    runs = {}
    for path in sorted(folder.glob("*/validation_predictions.csv")):
        runs[path.parent.name] = {
            split: pd.read_csv(path.parent / f"{split}_predictions.csv")[["tx_id", "label", column]]
            .rename(columns={column: "score"}) for split in SPLITS}
    if not runs:
        raise FileNotFoundError(f"No predictions found in {folder}.")
    return runs


def evaluate(run, common, types, levels):
    parts = {split: run[split][run[split].tx_id.isin(common[split])] for split in SPLITS}
    for split, part in parts.items():
        if len(part) != len(common[split]):
            raise ValueError(f"Missing {split} predictions for the common cohort.")
    validation, test = parts["validation"], parts["test"]
    threshold = choose_threshold(validation.label, validation.score)
    return {
        "validation_average_precision": float(average_precision_score(validation.label,
                                                                      validation.score)),
        "test_average_precision": float(average_precision_score(test.label, test.score)),
        "test_at_validation_threshold": classification_at(test.label, test.score, threshold),
        **{f"test_recall_at_precision_{level}": recall_at_precision(test.label, test.score, level)
           for level in levels},
        "test_by_pattern": pattern_breakdown(test.label, test.score, threshold,
                                             [types.get(tx_id) for tx_id in test.tx_id]),
        "all_targets_test_average_precision": float(average_precision_score(
            run["test"].label, run["test"].score)),
        "all_targets_test_n": len(run["test"]),
    }


def flatten(result, levels):
    values = {"AP validation": result["validation_average_precision"],
              "AP test": result["test_average_precision"],
              "F1 test": result["test_at_validation_threshold"]["f1"],
              "Précision test": result["test_at_validation_threshold"]["precision"],
              "Rappel test": result["test_at_validation_threshold"]["recall"]}
    for level in levels:
        values[f"Rappel à précision ≥ {level}"] = result[f"test_recall_at_precision_{level}"]
    for group, stats in result["test_by_pattern"].items():
        values[f"rappel:{group}"] = stats["recall"]
        values[f"ap:{group}"] = stats["average_precision"]
    return values


def summarize(results, levels):
    frame = pd.DataFrame([flatten(r, levels) for r in results.values()])
    return {column: {"mean": float(frame[column].mean()),
                     "std": float(frame[column].std(ddof=1)) if len(frame) > 1 else None}
            for column in frame}


def cell(stat, digits=3):
    if stat is None or np.isnan(stat["mean"]):
        return "—"
    text = f"{stat['mean']:.{digits}f}"
    return text if stat["std"] is None else f"{text} ± {stat['std']:.{digits}f}"


def tables(summary, runs_count, levels, positives):
    main = ["AP validation", "AP test", "F1 test", "Précision test", "Rappel test",
            *[f"Rappel à précision ≥ {level}" for level in levels]]
    rows = ["| Model | Runs | " + " | ".join(map(display_name, main)) + " |", "|" + "---|" * (len(main) + 2)]
    for name, stats in summary.items():
        rows.append(f"| {display_name(name)} | {runs_count[name]} | "
                    + " | ".join(cell(stats.get(c)) for c in main) + " |")
    groups = [g for g in ("tous", "locaux", "longs", "hors motif", *PATTERN_TYPES)
              if g in positives]
    header = " | ".join(f"{display_name(g)} ({positives[g]})" for g in groups)
    detail = ["| Model | " + header + " |", "|" + "---|" * (len(groups) + 1)]
    for name, stats in summary.items():
        detail.append(f"| {display_name(name)} | "
                      + " | ".join(cell(stats.get(f"rappel:{g}"), 2) for g in groups) + " |")
    ap = ["| Model | " + header + " |", "|" + "---|" * (len(groups) + 1)]
    for name, stats in summary.items():
        ap.append(f"| {display_name(name)} | " + " | ".join(cell(stats.get(f"ap:{g}"), 3) for g in groups)
                  + " |")
    return ("\n".join(rows)
            + "\n\nTest recall at the validation threshold by pattern group "
              "(counts show positives)\n\n" + "\n".join(detail)
            + "\n\nTest AP by group (group positives versus all negatives)\n\n"
            + "\n".join(ap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter3.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["evaluation"]
    levels = cfg["precision_levels"]
    out = ROOT / config["output"]
    patterns = pd.read_parquet(ROOT / config["data"]["processed"] / "patterns.parquet")
    types = dict(zip(patterns.tx_id, patterns.pattern_type))
    reference = next(iter(load_runs(out / cfg["common_set"], "score").values()))
    common = {split: set(reference[split].tx_id) for split in SPLITS}
    models = {"Aléatoire": {}}
    for seed in config["seeds"]:
        rng = np.random.default_rng(seed)
        models["Aléatoire"][f"seed{seed}"] = {
            split: reference[split][["tx_id", "label"]].assign(
                score=rng.random(len(reference[split]))) for split in SPLITS}
    for model in cfg["models"]:
        models[model["name"]] = load_runs(out / model["run"], model.get("column", "score"))
    results = {name: {run: evaluate(data, common, types, levels) for run, data in runs.items()}
               for name, runs in models.items()}
    summary = {name: summarize(r, levels) for name, r in results.items()}
    test = reference["test"]
    positives = {g: s["positive"] for g, s in next(iter(next(iter(results.values())).values()))
                 ["test_by_pattern"].items()}
    report = {
        "common_set": {split: {"targets": len(common[split]),
                               "positive": int(reference[split].label.sum())}
                       for split in SPLITS},
        "test_prevalence": float(test.label.mean()),
        "results": results, "summary": summary,
    }
    write_json(out / "models.json", report)
    markdown = (f"Common cohort: {len(common['validation']):,} validation targets and "
                f"{len(common['test']):,} test targets ({int(test.label.sum())} positives, "
                f"prevalence {test.label.mean():.2%}).\n\n"
                + tables(summary, {n: len(r) for n, r in results.items()}, levels, positives))
    (out / "models.md").write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
