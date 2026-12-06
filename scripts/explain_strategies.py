"""Compare five explanation strategies on the common test cohort.

Explain all eligible laundering transactions plus sampled false alerts
at each model's validation threshold. E0 samples randomly, E1 and E2
use Cypher, E3 uses PGExplainer on M2, and E5 uses target features.
Store explanations in Neo4j and verify Cypher correctness against Python.
"""

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch

from xai_aml.cohort import choose_cohort, load_predictions, pattern_index, train_pg
from xai_aml.common import ROOT, load_config, seed_everything, state_fingerprint, write_json
from xai_aml.data import ContextIndex, check_temporal, drop_edges
from xai_aml.descriptors import DESCRIPTORS
from xai_aml.explainers.attributes import (GROUPS, attribute_groups, donor_rows, keep_only,
                                           rank_groups)
from xai_aml.explainers.cypher import (NEIGHBOURS, PATH_KINDS, PATHS, cypher_candidates,
                                       reference_neighbours, reference_paths)
from xai_aml.explainers.pg_explainer import topk_context
from xai_aml.explanation_quality import (characterization, decision, fidelity, jaccard,
                                         perturbation, shape)
from xai_aml.model import load_model
from xai_aml.neo4j_store import CORRECTNESS_QUERY, Neo4jStore
from xai_aml.scorers import M1Scorer, M2Scorer

RUN = "iter4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter4.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, pg_cfg = config["explanation"], config["explanation"]["pg"]
    seed, k, repeats = config["seed"], cfg["budget"], cfg["random_repeats"]
    device = config["training"]["device"]
    seed_everything(seed, config["training"]["threads"])
    folder, out = ROOT / config["data"]["processed"], ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    temporal = check_temporal(manifest, config)
    dataset_id = manifest["dataset_id"]
    graphs = {s: torch.load(folder / f"{s}.pt", weights_only=False) for s in ("train", "test")}
    test_graph = graphs["test"]
    hops, cap = config["model"]["layers"], config["training"]["max_context_edges"]
    index = ContextIndex(test_graph, hops, cap, temporal)
    pairs, times = test_graph.edge_index.T.numpy(), test_graph.timestamps.numpy()
    edge_of = {tx: i for i, tx in enumerate(test_graph.tx_ids)}

    test, thresholds, scores = load_predictions(config)
    positives, alerts = choose_cohort(test, thresholds, scores,
                                      config["cohort"]["false_alerts"], seed)
    cohort = {name: positives + alerts[name] for name in config["models"]}
    targets = sorted(set().union(*cohort.values()), key=edge_of.get)
    contexts = {tx: index.context(edge_of[tx]) for tx in targets}
    if any(c is None for c in contexts.values()):
        raise AssertionError("A cohort target has no eligible context.")
    print(f"Cohort: {len(positives)} laundering cases, with false alerts "
          f"{ {n: len(a) for n, a in alerts.items()} }", flush=True)
    kinds, mates, prior_mates = pattern_index(ROOT / config["data"]["patterns"],
                                              test_graph.tx_ids, times)

    def arrays(context):
        edges = context.original_edge_indices.numpy()
        return (pairs[edges, 0], pairs[edges, 1], times[edges],
                [test_graph.tx_ids[i] for i in edges], int(context.target_pos))

    # Check Neo4j E1 and E2 against Python on the strict context.
    sizes = {tx: contexts[tx].num_edges for tx in targets}
    by_size = sorted(targets, key=sizes.get)
    probes = {"médian": by_size[len(by_size) // 2], "plus grand": by_size[-1]}
    with Neo4jStore() as store:
        candidates, cypher_seconds = cypher_candidates(store, dataset_id, targets, k)
        profiles = {name: {"tx_id": tx, "context_edges": sizes[tx],
                           "E1": store.profile(NEIGHBOURS, dataset=dataset_id, ids=[tx], k=k),
                           "E2": store.profile(PATHS, dataset=dataset_id, ids=[tx], k=k)}
                    for name, tx in probes.items()}
    for tx in targets:
        *columns, ids, position = arrays(contexts[tx])
        expected = {"E1": reference_neighbours(*columns, ids, position, k),
                    "E2": reference_paths(*columns, ids, position, k)}
        if candidates[tx] != expected:
            raise AssertionError(f"Cypher and Python E1/E2 disagree for {tx}.")
    print(f"Cypher E1/E2: {cypher_seconds}", flush=True)

    # Verify frozen models, Cypher descriptors, and scores with the identity mask.
    m2_spec = next(s for s in config["models"].values() if s["kind"] == "m2")
    model, checkpoint = load_model(ROOT / m2_spec["run"] / "model.pt", device)
    if checkpoint["dataset_id"] != dataset_id:
        raise ValueError("M2 and the prepared data use different training subsets.")
    model.requires_grad_(False)
    fingerprint = state_fingerprint(model)
    scorers = {}
    for name, spec in config["models"].items():
        if spec["kind"] == "m2":
            scorers[name] = M2Scorer(model, device)
        else:
            gbm = pickle.loads((ROOT / spec["run"] / "model.pkl").read_bytes())
            scorers[name] = M1Scorer(gbm, test_graph, cfg["path_cap"])
    descriptors = pd.read_parquet(ROOT / config["descriptors"]).set_index("tx_id")
    m1 = next(s for s in scorers.values() if isinstance(s, M1Scorer))
    for tx in targets:
        if m1.descriptors(contexts[tx]) != descriptors.loc[tx, DESCRIPTORS].tolist():
            raise AssertionError(f"Recomputed descriptors disagree with Cypher for {tx}.")
    for name, scorer in scorers.items():
        tolerance = 1e-5 if isinstance(scorer, M2Scorer) else 1e-12
        for tx in cohort[name]:
            got = scorer.score(contexts[tx], np.ones(contexts[tx].num_edges))[0][0]
            if abs(got - scores[name][tx]) > tolerance:
                raise AssertionError(f"{name}: the identity mask did not reproduce the saved score for {tx}.")

    train_index = ContextIndex(graphs["train"], hops, cap, temporal)
    explainers, pg_report = train_pg(model, train_index, checkpoint["train_indices"], pg_cfg,
                                     seed, device)
    main_seed = pg_cfg["seeds"][0]
    print(f"PGExplainer: { {s: round(r['seconds'], 1) for s, r in pg_report.items()} } s",
          flush=True)
    groups = attribute_groups(json.loads((folder / "encoder.json").read_text())["feature_names"])
    train = graphs["train"]
    donors = donor_rows(train.edge_attr[train.target_indices].numpy(), cfg["attribute_draws"],
                        np.random.default_rng(seed))

    records = []
    started_all = time.perf_counter()
    for code, (name, scorer) in enumerate(scorers.items()):
        threshold = thresholds[name]
        for tx in cohort[name]:
            context = contexts[tx]
            *columns, ids, position = arrays(context)
            rng = np.random.default_rng([seed, code, edge_of[tx]])
            n_candidates = context.num_edges - 1
            label = int(test_graph.y[edge_of[tx]])
            base = {"model": name, "tx_id": tx, "cohort": "blanchiment" if label else
                    "fausse alerte", "label": label,
                    "pattern": kinds.get(tx, "hors motif") if label else None,
                    "n_candidates": n_candidates, "trivial": n_candidates <= k,
                    "threshold": threshold, "mates_context": None, "mates_prior": None}
            if label and tx in mates:
                base["mates_context"] = len(set(ids) & mates[tx])
                base["mates_prior"] = len(prior_mates[tx])
            local = {t: j for j, t in enumerate(ids)}
            selections, extra = {}, {}
            if n_candidates:
                candidate_positions = [j for j in range(context.num_edges) if j != position]
                selections["E0"] = sorted(rng.choice(candidate_positions, min(k, n_candidates),
                                                     replace=False).tolist())
                for strategy in ("E1", "E2"):
                    found = candidates[tx][strategy]
                    chosen = found if strategy == "E1" else found["selection"]
                    selections[strategy] = [local[t] for t in chosen]
                    extra[strategy] = {"seconds": cypher_seconds[strategy] / len(targets),
                                       "model_calls": 0}
                extra["E0"] = {"seconds": 0.0, "model_calls": 0}
                extra["E2"]["units"] = [PATH_KINDS[u] for u in candidates[tx]["E2"]["units"]]
                extra["E2"]["paths_available"] = candidates[tx]["E2"]["available"]
                if isinstance(scorer, M2Scorer):
                    for pg_seed, explainer in explainers.items():
                        started = time.perf_counter()
                        mask = explainer.score(model, context)
                        chosen = topk_context(mask, position, k)
                        key = "E3" if pg_seed == main_seed else f"E3 graine {pg_seed}"
                        selections[key] = chosen
                        extra[key] = {"seconds": time.perf_counter() - started, "model_calls": 1,
                                      "explainer_seed": pg_seed,
                                      "selected_scores": [float(mask[j]) for j in chosen]}
            reference, metrics, random = fidelity(scorer, context, selections, repeats, rng,
                                                  extra_sizes=[min(k, n_candidates)])
            p0, logit0 = reference["p_original"], reference["logit_original"]
            for strategy, chosen in selections.items():
                m, witness = metrics[strategy], random[len(chosen)]
                record = {**base, "strategy": strategy, **reference, **m,
                          **{f"random_{key}": witness[key] for key in
                             ("fid_plus", "fid_minus", "fid_plus_logit", "fid_minus_logit")},
                          **decision(p0, m["p_keep"], m["p_remove"], threshold),
                          "characterization": characterization(m["fid_plus"], m["fid_minus"]),
                          "selection": [ids[j] for j in chosen], "size": len(chosen),
                          **shape(context, chosen), "explainer_seed": None, "units": None,
                          "paths_available": None, "selected_scores": None,
                          **extra[strategy]}
                if base["mates_context"] is not None:
                    hits = len(set(record["selection"]) & mates[tx])
                    union = len(chosen) + base["mates_context"] - hits
                    record.update(hits=hits,
                                  precision=hits / len(chosen) if chosen else np.nan,
                                  recall=hits / base["mates_context"] if base["mates_context"]
                                  else np.nan, iou=hits / union if union else np.nan)
                records.append(record)
            # Measure stability by removing uncited legitimate transactions with the model frozen.
            for record in records[len(records) - len(selections):]:
                strategy = record["strategy"]
                if strategy == "E0" or strategy.startswith("E3 graine"):
                    continue
                jaccards, deltas = [], []
                for _ in range(cfg["perturbation"]["repeats"]):
                    removed = perturbation(context, selections[strategy],
                                           cfg["perturbation"]["fraction"], rng)
                    if removed is None:
                        break
                    reduced = drop_edges(context, removed)
                    *r_columns, r_ids, r_position = arrays(reduced)
                    if strategy == "E1":
                        again = reference_neighbours(*r_columns, r_ids, r_position, k)
                    elif strategy == "E2":
                        again = reference_paths(*r_columns, r_ids, r_position, k)["selection"]
                    else:
                        mask = explainers[main_seed].score(model, reduced)
                        again = [r_ids[j] for j in topk_context(mask, r_position, k)]
                    jaccards.append(jaccard(record["selection"], again))
                    deltas.append(abs(scorer.score(reduced, np.ones(reduced.num_edges))[0][0]
                                      - p0))
                record["stability_jaccard"] = float(np.mean(jaccards)) if jaccards else np.nan
                record["stability_delta_p"] = float(np.mean(deltas)) if deltas else np.nan
            if "E3" in selections:
                e3 = [r for r in records[len(records) - len(selections):]
                      if r["strategy"].startswith("E3")]
                seed_jaccard = jaccard(e3[0]["selection"], e3[1]["selection"])
                for r in e3:
                    r["seed_jaccard"] = seed_jaccard
            # E5 uses target feature groups with the full context.
            started = time.perf_counter()
            order, removed = rank_groups(scorer, context, groups, donors, logit0)
            seconds = time.perf_counter() - started
            kept = {g: keep_only(scorer, context, groups, donors, [g]) for g in GROUPS}
            nothing = keep_only(scorer, context, groups, donors, [])
            top = order[0]
            record = {
                **base, "strategy": "E5", **reference, "attribute": top, "attribute_order": order,
                "p_keep": kept[top]["p"], "p_remove": removed[top]["p"],
                "fid_plus": p0 - removed[top]["p"], "fid_minus": p0 - kept[top]["p"],
                "fid_plus_logit": logit0 - removed[top]["logit"],
                "fid_minus_logit": logit0 - kept[top]["logit"],
                "random_fid_plus": float(np.mean([p0 - removed[g]["p"] for g in GROUPS])),
                "random_fid_minus": float(np.mean([p0 - kept[g]["p"] for g in GROUPS])),
                "random_fid_plus_logit": float(np.mean([logit0 - removed[g]["logit"]
                                                        for g in GROUPS])),
                "random_fid_minus_logit": float(np.mean([logit0 - kept[g]["logit"]
                                                         for g in GROUPS])),
                **decision(p0, kept[top]["p"], removed[top]["p"], threshold),
                "characterization": characterization(p0 - removed[top]["p"], p0 - kept[top]["p"]),
                "selection": [], "size": 1, "seconds": seconds,
                "model_calls": len(GROUPS) * len(donors),
                **{f"drop_{g}": p0 - removed[g]["p"] for g in GROUPS},
                **{f"drop_logit_{g}": logit0 - removed[g]["logit"] for g in GROUPS},
                "structure_drop": p0 - reference["p_empty"],
                "structure_drop_logit": logit0 - reference["logit_empty"],
                "attributes_drop": p0 - nothing["p"],
                "attributes_drop_logit": logit0 - nothing["logit"],
            }
            jaccards, deltas = [], []
            for _ in range(cfg["perturbation"]["repeats"]):
                drop = perturbation(context, [], cfg["perturbation"]["fraction"], rng)
                if drop is None:
                    break
                reduced = drop_edges(context, drop)
                p_reduced, logit_reduced = scorer.score(reduced, np.ones(reduced.num_edges))
                again = rank_groups(scorer, reduced, groups, donors, logit_reduced[0])[0][0]
                jaccards.append(float(again == top))
                deltas.append(abs(p_reduced[0] - p0))
            record["stability_jaccard"] = float(np.mean(jaccards)) if jaccards else np.nan
            record["stability_delta_p"] = float(np.mean(deltas)) if deltas else np.nan
            records.append(record)
        print(f"{name}: explained {len(cohort[name])} targets, "
              f"{time.perf_counter() - started_all:.0f} s", flush=True)
    if state_fingerprint(model) != fingerprint:
        raise AssertionError("M2 parameters changed while generating explanations.")

    # Store one Neo4j explanation per model, strategy, and target. Verify correctness in Cypher.
    def node_id(r):
        return f"{RUN}:{r['model']}:{r['strategy']}:{r['tx_id']}"
    numeric = ("fid_plus", "fid_minus", "fid_plus_logit", "fid_minus_logit", "p_original",
               "p_keep", "p_remove", "random_fid_plus", "random_fid_minus")
    saved = [{"id": node_id(r), "dataset_id": dataset_id, "run": RUN, "model": r["model"],
              "strategy": r["strategy"], "k": k, "cohort": r["cohort"], "label": r["label"],
              "split": "test", "target_tx_id": r["tx_id"], "selected_tx_ids": r["selection"],
              "selected_scores": r.get("selected_scores"),
              "attributes": [r["attribute"]] if r["strategy"] == "E5" else None,
              "model_fingerprint": fingerprint if r["model"] == "M2" else None,
              "metrics": {key: r[key] for key in numeric}} for r in records]
    with Neo4jStore() as store:
        started = time.perf_counter()
        store.save_explanations(saved)
        save_seconds = time.perf_counter() - started
        started = time.perf_counter()
        correctness = {row["id"]: row for row in
                       store.query(CORRECTNESS_QUERY, dataset=dataset_id, run=RUN)}
        correctness_seconds = time.perf_counter() - started
    checked = 0
    for r in records:
        if r["mates_context"] is None or r["strategy"] == "E5":
            continue
        row = correctness[node_id(r)]
        if (row["hits"], row["size"], row["prior_mates"]) != (r["hits"], r["size"],
                                                              r["mates_prior"]):
            raise AssertionError(f"Cypher and Python correctness disagree for {node_id(r)}.")
        checked += 1

    frame = pd.DataFrame(records)
    frame.to_parquet(out / "explanations.parquet", index=False)
    write_json(out / "run.json", {
        "dataset_id": dataset_id, "temporal": temporal, "budget": k, "models": config["models"],
        "thresholds": thresholds, "cohort": {"positives": len(positives),
                                             "false_alerts": {n: len(a) for n, a in alerts.items()},
                                             "targets": len(targets)},
        "cypher_seconds": cypher_seconds, "cypher_profiles": profiles,
        "pg": {str(s): r for s, r in pg_report.items()},
        "neo4j_save_seconds": save_seconds, "correctness_query_seconds": correctness_seconds,
        "explanation_seconds": time.perf_counter() - started_all,
        "checks": {"cypher_matches_python": True, "descriptors_match_cypher": True,
                   "identity_mask_matches_predictions": True, "model_unchanged": True,
                   "correctness_cypher_matches_python": checked},
        "removal": "M2 masks messages in both directions in all layers. M1 "
                   "recomputes descriptors. Both keep target features and ports fixed.",
    })
    print(f"{len(records)} explanations. Verified correctness for {checked}. "
          f"Output: {out.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
