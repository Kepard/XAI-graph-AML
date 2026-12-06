"""Train M1 gradient boosting with transaction-only and graph feature sets.

Use the same seed-specific training samples as M2. m1_attributes uses
transaction features without ports. m1 adds strict ports and earlier
neighborhood descriptors from Cypher.
"""

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.data import check_temporal, training_selection
from xai_aml.tabular import feature_matrix

VARIANTS = {"m1_attributes": {"ports": False, "descriptors": False},
            "m1": {"ports": True, "descriptors": True}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter3.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    folder = ROOT / config["data"]["processed"]
    out = ROOT / config["output"]
    manifest = json.loads((folder / "manifest.json").read_text())
    check_temporal(manifest, config)
    graphs = {split: torch.load(folder / f"{split}.pt", weights_only=False)
              for split in ("train", "validation", "test")}
    names = json.loads((folder / "encoder.json").read_text())["feature_names"]
    descriptors = pd.read_parquet(out / "descriptors.parquet")
    targets = {split: graphs[split].target_indices.numpy() for split in ("validation", "test")}
    for seed in config["seeds"]:
        selection = training_selection(graphs["train"].y.numpy(),
                                       config["training"]["max_train_negatives"],
                                       np.random.default_rng(seed))
        labels = graphs["train"].y[selection].numpy()
        for variant, options in VARIANTS.items():
            def features(graph, indices):
                return feature_matrix(graph, indices, names,
                                      descriptors if options["descriptors"] else None,
                                      ports=options["ports"])
            matrix, feature_names = features(graphs["train"], selection)
            model = HistGradientBoostingClassifier(
                max_iter=config["gbm"]["max_iter"], learning_rate=config["gbm"]["learning_rate"],
                class_weight="balanced", random_state=seed)
            started = time.perf_counter()
            model.fit(matrix, labels)
            fit_seconds = time.perf_counter() - started
            run = out / variant / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            # Save the model for explain_strategies.py.
            (run / "model.pkl").write_bytes(pickle.dumps(model))
            for split, indices in targets.items():
                graph = graphs[split]
                score = model.predict_proba(features(graph, indices)[0])[:, 1]
                pd.DataFrame({"tx_id": [graph.tx_ids[int(i)] for i in indices],
                              "label": graph.y[indices].numpy(), "score": score}
                             ).to_csv(run / f"{split}_predictions.csv", index=False)
            write_json(run / "run.json", {
                "variant": variant, "seed": seed, "features": feature_names,
                "train": {"transactions": len(selection), "positive": int(labels.sum())},
                "fit_seconds": fit_seconds, "iterations": int(model.n_iter_),
                "parameters": {k: v for k, v in model.get_params().items()
                               if isinstance(v, (int, float, str, bool, type(None)))},
            })
            print(f"{variant}, seed {seed}: {len(feature_names)} features, "
                  f"{fit_seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
