"""Measure the effect of local decoys on explanations and redundancy (H3, 5c).

Freeze the iteration 5 models, PGExplainer, cohort, and thresholds. For
each decoy kind and fraction of the context, recompute k = 5 explanations
and G-structure redundancy.

Use a separate Neo4j dataset containing the perturbed strict two-hop
contexts, known patterns, and transactions marked :Decoy. At level zero,
Cypher candidates and descriptors reproduce the full graph's results.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from explanation_report import display_name

from xai_aml.cohort import choose_cohort
from xai_aml.common import ROOT, load_config, write_json
from xai_aml.data import ContextIndex, build_test_graph
from xai_aml.decoys import is_decoy, make_decoys, perturbed_frame, select
from xai_aml.descriptors import DESCRIPTORS, local_descriptors
from xai_aml.explain_run import explain_cohort, prepare_setting, save_and_check
from xai_aml.explanation_quality import jaccard
from xai_aml.neo4j_store import Neo4jStore

DETERMINISTIC = ("E1", "E2", "E3", "E3 graine 43", "E5", "E1+E5", "G-structure", "G-complète",
                 "G*")
COMPARED = ("fid_plus", "fid_plus_logit", "fid_minus_fixed", "fid_minus", "gain", "gain_fixed")


def percent(level):
    return int(round(100 * level))


def import_sub(store, sub_id, rows, patterns, manifest):
    """Import the perturbed cohort and its patterns, labeling decoy transactions."""
    store.delete_dataset(sub_id)
    store.import_transactions(rows, {"dataset_id": sub_id, **manifest})
    store.query("MATCH (t:Transaction {dataset_id: $d}) WHERE t.tx_id STARTS WITH 'leurre:' "
                "SET t:Decoy", d=sub_id)
    store.import_patterns([{**p, "dataset_id": sub_id} for p in patterns])


def check_level_zero(records, path):
    """Check that level zero reproduces deterministic k = 5 and G* results from iteration 5."""
    previous = pd.read_parquet(ROOT / path)
    previous = previous[(previous.budget == 5) | (previous.strategy == "G*")].set_index(
        ["model", "strategy", "tx_id"])
    compared = 0
    for r in records:
        if r["strategy"] not in DETERMINISTIC:
            continue
        old = previous.loc[(r["model"], r["strategy"], r["tx_id"])]
        tolerance = 1e-5 if r["model"] == "M2" else 1e-12
        if (list(old.transactions) != r["transactions"]
                or list(old.attributes) != r["attributes"]
                or any(abs(old[key] - r[key]) > tolerance for key in COMPARED)):
            raise AssertionError(f"Level zero differs from iteration 5: {r['model']} {r['strategy']} "
                                 f"{r['tx_id']}.")
        compared += 1
    return compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter6b.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Quick check: use only the first N targets per model")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, dcfg = config["explanation"], config["decoys"]
    out = ROOT / config["output"]
    base = prepare_setting(config)
    reference_pg = json.loads((ROOT / "outputs/iter5/run.json").read_text())["pg"]
    for pg_seed, report in base.pg_report.items():
        if report["fingerprint"] != reference_pg[str(pg_seed)]["fingerprint"]:
            raise AssertionError("PGExplainer differs from the iteration 5 checkpoint.")
    positives, alerts = choose_cohort(base.test, base.thresholds, base.scores,
                                      config["cohort"]["false_alerts"], config["seed"])
    cohort = {name: positives + alerts[name] for name in config["models"]}
    if args.limit:
        cohort = {name: members[:args.limit] for name, members in cohort.items()}
        out = out / "essai"
    out.mkdir(parents=True, exist_ok=True)
    targets = sorted(set().union(*cohort.values()), key=base.edge_of.get)

    folder = ROOT / config["data"]["processed"]
    frame = pd.read_parquet(folder / "transactions.parquet")
    if frame.tx_id.tolist() != base.graph.tx_ids:
        raise AssertionError("The transaction order differs from the test graph.")
    contexts = {tx: base.index.context(base.edge_of[tx]) for tx in targets}
    sizes = {tx: c.num_edges - 1 for tx, c in contexts.items()}
    with Neo4jStore() as store:
        patterns = [p for p in store.fetch_patterns(base.dataset_id)
                    if set(p["tx_ids"]) & set(targets)]
    row_of = {tx: i for i, tx in enumerate(frame.tx_id)}
    # Append decoys so the original rows retain their indices.
    pattern_rows = {row_of[t] for p in patterns for t in p["tx_ids"]}

    rng = np.random.default_rng(dcfg["seed"])
    decoys, possible = {}, {}
    for kind in dcfg["kinds"]:
        decoys[kind], possible[kind] = make_decoys(frame, targets, sizes, kind,
                                                   max(dcfg["levels"]),
                                                   dcfg["chain_window_seconds"], rng)
    path_possible = {tx: possible["chemins"][tx]["chaîne amont"] for tx in targets}

    runs = [("aucun", 0.0)] + [(kind, level) for kind in dcfg["kinds"]
                               for level in dcfg["levels"]]
    records, reports, compared, checked = [], {}, None, 0
    started_all = time.perf_counter()
    for kind, level in runs:
        kept = (decoys["chemins"].iloc[:0] if kind == "aucun"
                else select(decoys[kind], level, sizes))
        sub_id = f"{base.dataset_id}-{config.get('dataset_tag', '6b')}-{kind}-{percent(level)}"
        started = time.perf_counter()
        perturbed = perturbed_frame(frame, kept)
        graph = (base.graph if kept.empty else
                 build_test_graph(perturbed, base.encoder, base.temporal))
        build_seconds = time.perf_counter() - started
        # Import the perturbed two-hop contexts (a decoy can expose earlier
        # transfers) and the cohort's patterns into the small database.
        index = ContextIndex(graph, config["model"]["layers"], dcfg["max_context_edges"],
                             base.temporal)
        edge_of = {tx: i for i, tx in enumerate(graph.tx_ids)}
        perturbed_contexts = {tx: index.context(edge_of[tx]) for tx in targets}
        rows = set().union(*(set(c.original_edge_indices.tolist())
                             for c in perturbed_contexts.values())) | pattern_rows
        neighbourhood = perturbed.iloc[sorted(rows)]
        with Neo4jStore() as store:
            started = time.perf_counter()
            import_sub(store, sub_id, neighbourhood, patterns,
                       {"base": base.dataset_id, "kind": kind, "level": level})
            import_seconds = time.perf_counter() - started
            descriptors, descriptor_seconds = local_descriptors(store, sub_id, targets,
                                                                path_cap=cfg["path_cap"])
        descriptors = descriptors.set_index("tx_id")
        if kind == "aucun" and not descriptors.equals(base.descriptors.loc[targets, DESCRIPTORS]):
            raise AssertionError("Descriptors at level zero differ from the full database.")
        setting = prepare_setting(config, graph=graph, dataset_id=sub_id,
                                  explainers=base.explainers, pg_report=base.pg_report,
                                  descriptors=descriptors,
                                  max_context_edges=dcfg["max_context_edges"])
        level_records, report = explain_cohort(setting, cohort, cfg["budgets"], stability=False,
                                               redundancy=cfg["redundancy"],
                                               check_scores=kind == "aucun")
        if kind == "aucun":
            compared = check_level_zero(level_records, "outputs/iter5/explanations.parquet")
        in_context = {tx: sum(is_decoy(graph.tx_ids[i])
                              for i in c.original_edge_indices.tolist())
                      for tx, c in perturbed_contexts.items()}
        for r in level_records:
            r.update(kind=kind, level=level, decoys_in_context=in_context[r["tx_id"]],
                     decoys_in_explanation=sum(map(is_decoy, r["transactions"])),
                     second_decoys=sum(map(is_decoy, r.get("second_transactions") or [])),
                     path_possible=path_possible[r["tx_id"]])
        save_seconds, level_checked = save_and_check(
            setting, level_records, f"{config['run']}-{kind}-{percent(level)}",
            extra=lambda r: {"decoy_kind": r["kind"], "decoy_level": r["level"]})
        checked += level_checked
        records += level_records
        reports[f"{kind} {percent(level)} %"] = {
            "dataset_id": sub_id, "decoys": len(kept), "graph_seconds": build_seconds,
            "neighbourhood_transactions": len(neighbourhood),
            "neo4j_import_seconds": import_seconds, "descriptor_seconds": descriptor_seconds,
            "neo4j_save_seconds": save_seconds, **report}
        print(f"{display_name(kind)} {percent(level)}%: {len(kept)} decoys, "
              f"{report['explanation_seconds']:.0f} s", flush=True)

    # Measure stability against the same target's level-zero explanation.
    def names(r):
        return set(r["transactions"]) | set(r["attributes"]) | set(r["absences"])
    zero = {(r["model"], r["strategy"], r["tx_id"]): names(r) for r in records
            if r["kind"] == "aucun"}
    for r in records:
        r["jaccard_level0"] = jaccard(names(r), zero[(r["model"], r["strategy"], r["tx_id"])])

    pd.DataFrame(records).to_parquet(out / "explanations.parquet", index=False)
    pd.concat([d.assign(kind=k) for k, d in decoys.items()]).to_parquet(out / "decoys.parquet",
                                                                        index=False)
    write_json(out / "run.json", {
        "base_dataset_id": base.dataset_id, "run": config["run"], "decoys": dcfg,
        "thresholds": base.thresholds,
        "cohort": {"positives": len(positives),
                   "false_alerts": {n: len(a) for n, a in alerts.items()},
                   "targets": len(targets)},
        "patterns": len(patterns),
        "targets_with_possible_decoys": {
            kind: {shape: int(sum(p[shape] for p in possible[kind].values()))
                   for shape in next(iter(possible[kind].values()))}
            for kind in dcfg["kinds"]},
        "levels": reports, "seconds": time.perf_counter() - started_all,
        "pg": {str(s): r for s, r in base.pg_report.items()},
        "checks": {"pg_equals_iteration5": True, "level0_descriptors_equal_full_base": True,
                   "level0_reproduces_iteration5": compared,
                   "correctness_cypher_matches_python": checked},
    })
    print(f"{len(records)} explanations. Level zero matched iteration 5 on {compared}."
          f"verified correctness for {checked}. Output: {out}", flush=True)


if __name__ == "__main__":
    main()
