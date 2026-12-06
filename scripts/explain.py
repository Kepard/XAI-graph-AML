"""Train PGExplainer on training contexts and inspect validation and test cases."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from xai_aml.common import ROOT, load_config, seed_everything, state_fingerprint, write_json
from xai_aml.data import ContextIndex, check_temporal
from xai_aml.evaluation import evaluate_context
from xai_aml.explainers.pg_explainer import TransactionPGExplainer, topk_context
from xai_aml.model import load_model
from xai_aml.neo4j_store import Neo4jStore
from xai_aml.visualization import draw_explanation


def choose_cases(graph, indices, count, seed, index, probabilities=None, min_context_edges=1):
    """Select a varied inspection cohort for illustration."""
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=int)
    positive = indices[graph.y[indices].numpy() == 1]
    negative = indices[graph.y[indices].numpy() == 0]
    rng.shuffle(positive)
    rng.shuffle(negative)
    high_score = []
    if probabilities is not None:
        high_score = sorted(negative, key=lambda i: -probabilities[int(i)])[:max(1, count // 3)]
    order = list(positive[:max(1, count // 2)]) + high_score + list(negative) + list(positive)
    cases, seen = [], set()
    for i in order:
        if int(i) in seen:
            continue
        seen.add(int(i))
        context = index.context(int(i))
        if context is not None:
            # Keep isolated positives for evaluation because an empty explanation
            # is informative. Choose negative cases with more candidates than
            # the top-k budget to allow a meaningful selection.
            positive_evaluation_case = probabilities is not None and int(graph.y[i]) == 1
            if positive_evaluation_case or context.num_edges - 1 >= min_context_edges:
                cases.append((int(i), context))
        if len(cases) >= count:
            break
    if not cases:
        raise ValueError("No eligible nontrivial contexts for PGExplainer.")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Graine de PGExplainer uniquement")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["explanation"]
    seed = args.seed if args.seed is not None else config["seed"]
    seed_everything(seed, config["training"]["threads"])
    folder = ROOT / config["data"]["processed"]
    out = ROOT / config["output"]
    run = out / f"pg_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_model(out / "model.pt", config["training"]["device"])
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["dataset_id"] != checkpoint["dataset_id"]:
        raise ValueError("The model and data use different training subsets.")
    temporal = check_temporal(manifest, config)
    model.requires_grad_(False)
    original_fingerprint = state_fingerprint(model)
    graphs, cases = {}, {}
    for split in ("train", "validation", "test"):
        graph = torch.load(folder / f"{split}.pt", weights_only=False)
        graphs[split] = graph
        index = ContextIndex(graph, config["model"]["layers"],
                             config["training"]["max_context_edges"], temporal)
        scores = None
        if split == "train":
            indices = checkpoint["train_indices"]
            count = cfg["training_cases"]
        else:
            predictions = pd.read_csv(out / f"{split}_predictions.csv")
            indices = predictions.edge_index.to_numpy()
            scores = dict(zip(indices, predictions.p_illicit))
            count = cfg[f"{split}_cases"]
        # Use the same cohort for every explainer seed so only training varies.
        minimum = 1 if split == "train" else cfg["top_k"] + 1
        cases[split] = choose_cases(graph, indices, count, config["seed"], index, scores, minimum)
        cases[split] = [(i, c.to(config["training"]["device"])) for i, c in cases[split]]
        print(f"Cas PG {split}: {len(cases[split])}", flush=True)
    explainer = TransactionPGExplainer(cfg["epochs"], cfg["learning_rate"],
                                      cfg["edge_size"], cfg["edge_entropy"])
    explainer.to(config["training"]["device"])
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(cfg["epochs"]):
        losses = [explainer.fit_step(epoch, model, cases["train"][i][1])
                  for i in rng.permutation(len(cases["train"]))]
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})
        print(f"PG epoch {epoch + 1:02d}: loss={np.mean(losses):.5f}", flush=True)
    pg_fingerprint = state_fingerprint(explainer)
    torch.save({"state_dict": explainer.state_dict(), "config": cfg, "seed": seed,
                "epoch": explainer._curr_epoch, "model_fingerprint": original_fingerprint,
                "dataset_id": manifest["dataset_id"], "fingerprint": pg_fingerprint},
               run / "explainer.pt")
    # Verify the reloaded explainer on the first real context.
    restored = TransactionPGExplainer(cfg["epochs"], cfg["learning_rate"],
                                     cfg["edge_size"], cfg["edge_entropy"])
    restored.load_state_dict(torch.load(run / "explainer.pt", weights_only=False)["state_dict"])
    restored.to(config["training"]["device"])
    restored._curr_epoch = explainer._curr_epoch
    probe = cases["validation"][0][1]
    torch.testing.assert_close(explainer.score(model, probe), restored.score(model, probe),
                               rtol=0, atol=1e-7)
    records = []
    with Neo4jStore() as store:
        for split in ("validation", "test"):
            for position, (index, context) in enumerate(cases[split]):
                started = time.perf_counter()
                scores = explainer.score(model, context)
                chosen = topk_context(scores, int(context.target_pos), cfg["top_k"])
                seconds = time.perf_counter() - started
                metrics = evaluate_context(model, context, chosen, cfg["random_repeats"], config["seed"])
                metrics["explanation_seconds"] = seconds
                graph = graphs[split]
                tx_id = graph.tx_ids[index]
                selected_ids = [graph.tx_ids[int(context.original_edge_indices[i])] for i in chosen]
                record = {
                    "id": f"{original_fingerprint[:12]}:{pg_fingerprint[:12]}:{tx_id}",
                    "dataset_id": manifest["dataset_id"], "target_tx_id": tx_id,
                    "target_edge_index": index, "split": split,
                    "label": int(graph.y[index]), "selected_tx_ids": selected_ids,
                    "selected_scores": [float(scores[i]) for i in chosen],
                    "model_fingerprint": original_fingerprint,
                    "explainer_fingerprint": pg_fingerprint, "explainer_seed": seed,
                    "metrics": metrics,
                }
                store.save_explanation(record)
                records.append(record)
                if split == "test":
                    draw_explanation(context, chosen, run / f"case_{position}.png",
                                     f"{tx_id} — p(suspect)={metrics['p_illicit_original']:.3f}")
    if state_fingerprint(model) != original_fingerprint:
        raise AssertionError("Detector parameters changed during explanation.")
    test_records = [r for r in records if r["split"] == "test"]
    keys = ("sufficiency_gap", "comprehensiveness", "random_sufficiency_gap_mean",
            "random_comprehensiveness_mean", "class_preserved", "explanation_seconds")
    report = {
        "seed": seed, "temporal": temporal, "history": history, "records": records,
        "test_means": {key: float(np.mean([r["metrics"][key] for r in test_records])) for key in keys},
        "model_unchanged": True, "checkpoint_reload_verified": True,
        "cohort": "Inspection cohort of positives, high scores, and negatives",
        "mask_semantics": "Coupled forward and reverse masks with the target, features, and ports kept",
    }
    write_json(run / "explanations.json", report)
    print(json.dumps(report["test_means"], indent=2), flush=True)
    print(f"Saved explanations to {run.relative_to(ROOT)} and Neo4j.", flush=True)


if __name__ == "__main__":
    main()
