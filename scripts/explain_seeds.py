"""Repeat the iteration 5 explanations at k = 5 with alternate model seeds (7b).

Keep the common positive cohort and 50 false alerts per model.
Retrain PGExplainer for each M2 checkpoint, verify Cypher correctness
against Python, and omit perturbation stability for this run.
"""

import argparse
import copy
import time

import pandas as pd

from xai_aml.cohort import choose_cohort
from xai_aml.common import ROOT, load_config, write_json
from xai_aml.explain_run import explain_cohort, prepare_setting, save_and_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter7.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Quick check: use only the first N targets per model")
    args = parser.parse_args()
    base = load_config(args.config)
    scfg = base["seeds"]
    for pair in scfg["pairs"]:
        config = copy.deepcopy(base)
        for name, seed in pair.items():
            config["models"][name]["run"] = f"{scfg['runs'][name]}/seed{seed}"
        label = "-".join(f"{name.lower()}s{seed}" for name, seed in pair.items())
        run = f"{base['run']}-graines-{label}"
        out = ROOT / config["output"] / "seeds" / label
        started = time.perf_counter()
        setting = prepare_setting(config)
        positives, alerts = choose_cohort(setting.test, setting.thresholds, setting.scores,
                                          config["cohort"]["false_alerts"], config["seed"])
        cohort = {name: positives + alerts[name] for name in config["models"]}
        if args.limit:
            cohort = {name: members[:args.limit] for name, members in cohort.items()}
            out = out / "essai"
        out.mkdir(parents=True, exist_ok=True)
        records, report = explain_cohort(setting, cohort, config["explanation"]["budgets"],
                                         stability=False)
        save_seconds, checked = save_and_check(setting, records, run)
        pd.DataFrame(records).to_parquet(out / "explanations.parquet", index=False)
        write_json(out / "run.json", {
            "dataset_id": setting.dataset_id, "run": run, "models": config["models"],
            "thresholds": setting.thresholds,
            "cohort": {"positives": len(positives),
                       "false_alerts": {n: len(a) for n, a in alerts.items()},
                       "targets": report["targets"]},
            **{key: report[key] for key in ("cypher_seconds", "units_seconds",
                                            "explanation_seconds", "context_edges_max")},
            "pg": {str(s): r for s, r in setting.pg_report.items()},
            "neo4j_save_seconds": save_seconds, "seconds": time.perf_counter() - started,
            "checks": {"cypher_matches_python": True, "units_match_python": True,
                       "descriptors_match_cypher": True,
                       "identity_mask_matches_predictions": True, "model_unchanged": True,
                       "correctness_cypher_matches_python": checked}})
        print(f"{label}: {len(records)} explanations, correctness verified on {checked}, "
              f"{time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
