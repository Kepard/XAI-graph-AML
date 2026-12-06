"""Train IBM Multi-GIN and a tabular baseline."""

import argparse
import copy
import json
import platform

import numpy as np
import pandas as pd
import torch
import torch_geometric
from sklearn.linear_model import LogisticRegression

from xai_aml.common import ROOT, load_config, seed_everything, state_fingerprint, write_json
from xai_aml.data import ContextIndex, check_temporal, collate_contexts, training_selection
from xai_aml.evaluation import prediction_metrics
from xai_aml.model import MultiGIN


def admissible(index, indices):
    """Return targets whose exact context fits the cutoff and count the exclusions."""
    accepted, excluded = [], []
    for i in indices:
        (accepted if index.edge_ids(int(i))[0] is not None else excluded).append(int(i))
    return accepted, excluded


def predict(model, index, indices, batch_size, device, target_only=False):
    """Rebuild contexts in batches while keeping only indices in memory.

    The target_only option masks neighboring messages while using the same
    model and batches to measure the contribution of context.
    """
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            contexts = [index.context(i) for i in indices[start:start + batch_size]]
            batch, targets = collate_contexts(contexts)
            batch, targets = batch.to(device), targets.to(device)
            mask = None
            if target_only:
                mask = torch.zeros(batch.num_edges, device=device)
                mask[targets] = 1
            logits = model(batch, mask)[targets]
            probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return np.array(probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    parser.add_argument("--seed", type=int, default=None,
                        help="Model seed. Writes to <output>/m2/seed<N>.")
    args = parser.parse_args()
    config = load_config(args.config)
    out = ROOT / config["output"]
    if args.seed is not None:
        config["seed"] = args.seed
        out = out / "m2" / f"seed{args.seed}"
    cfg = config["training"]
    seed_everything(config["seed"], cfg["threads"])
    device = torch.device(cfg["device"])
    folder = ROOT / config["data"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    temporal = check_temporal(manifest, config)
    graphs = {split: torch.load(folder / f"{split}.pt", weights_only=False)
              for split in ("train", "validation", "test")}
    # Subsample negatives only for training.
    graph = graphs["train"]
    rng = np.random.default_rng(config["seed"])
    selection = {"train": training_selection(graph.y.numpy(), cfg["max_train_negatives"], rng),
                 "validation": graphs["validation"].target_indices.numpy(),
                 "test": graphs["test"].target_indices.numpy()}
    indexes = {split: ContextIndex(graphs[split], config["model"]["layers"],
                                   cfg["max_context_edges"], temporal) for split in graphs}
    indices, coverage = {}, {}
    for split in graphs:
        indices[split], excluded = admissible(indexes[split], selection[split])
        coverage[split] = {
            "requested": len(selection[split]), "evaluated": len(indices[split]),
            "excluded_large_context": len(excluded),
            "excluded_positive": int(graphs[split].y[excluded].sum()),
        }
        print(f"Contextes {split}: {coverage[split]}", flush=True)
    # Keep only training contexts in memory.
    train_examples = [indexes["train"].context(i) for i in indices["train"]]
    labels = {s: graphs[s].y[indices[s]].numpy() for s in graphs}
    if any(len(np.unique(y)) < 2 for y in labels.values()):
        raise ValueError("An eligible split lost one class. Increase the context size cap or study window.")
    model = MultiGIN(graph.edge_attr.shape[1], config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    weights = torch.tensor([1., (labels["train"] == 0).sum() / labels["train"].sum()],
                           dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    best_score, best_state, best_epoch = -1, None, None
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(len(train_examples))
        losses = []
        for start in range(0, len(order), cfg["batch_size"]):
            batch_examples = [train_examples[i] for i in order[start:start + cfg["batch_size"]]]
            batch, targets = collate_contexts(batch_examples)
            batch, targets = batch.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(batch)[targets]
            loss = criterion(logits, batch.y[targets])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        probs = predict(model, indexes["validation"], indices["validation"], cfg["batch_size"],
                        device)
        metrics = prediction_metrics(labels["validation"], probs)
        score = metrics["average_precision"]
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "validation": metrics})
        print(f"Epoch {epoch + 1:02d}: loss={np.mean(losses):.4f}, val AP={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    # The tabular baseline uses transaction attributes only.
    feature_columns = [i for i in range(graph.edge_attr.shape[1]) if i not in (2, 3)]
    baseline = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config["seed"])
    baseline.fit(graph.edge_attr[indices["train"]][:, feature_columns].numpy(), labels["train"])
    report = {"dataset_id": manifest["dataset_id"], "seed": config["seed"],
              "best_epoch": best_epoch, "coverage": coverage, "history": history,
              "metrics": {}, "config": config, "temporal": temporal,
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "pyg": torch_geometric.__version__},
              "limitations": ["Small synthetic data window with few positives",
                              "Training negatives are subsampled and scores are uncalibrated",
                              "Contexts above the size cutoff are counted and excluded"]}
    for split in ("validation", "test"):
        probabilities = predict(model, indexes[split], indices[split], cfg["batch_size"], device)
        target_only = predict(model, indexes[split], indices[split], cfg["batch_size"], device,
                              target_only=True)
        reference = baseline.predict_proba(graphs[split].edge_attr[indices[split]][:, feature_columns])[:, 1]
        report["metrics"][split] = {
            "multi_gin": prediction_metrics(labels[split], probabilities),
            "logistic_regression": prediction_metrics(labels[split], reference),
            "multi_gin_target_only": prediction_metrics(labels[split], target_only),
        }
        pd.DataFrame({"edge_index": indices[split],
                      "tx_id": [graphs[split].tx_ids[i] for i in indices[split]],
                      "label": labels[split], "p_illicit": probabilities,
                      "p_baseline": reference, "score": probabilities,
                      "score_target_only": target_only}).to_csv(out / f"{split}_predictions.csv",
                                                                index=False)
    checkpoint = {"state_dict": best_state, "model_config": config["model"],
                  "edge_dim": graph.edge_attr.shape[1], "dataset_id": manifest["dataset_id"],
                  "config": config, "train_indices": indices["train"],
                  "fingerprint": state_fingerprint(model)}
    torch.save(checkpoint, out / "model.pt")
    write_json(out / "training.json", report)
    # Verify the checkpoint by comparing a prediction after reloading.
    restored = copy.deepcopy(model)
    restored.load_state_dict(torch.load(out / "model.pt", weights_only=False)["state_dict"])
    a = predict(model, indexes["test"], indices["test"][:8], 8, device)
    b = predict(restored, indexes["test"], indices["test"][:8], 8, device)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)
    print(json.dumps(report["metrics"], indent=2), flush=True)
    print("Model saved and reload verified.")


if __name__ == "__main__":
    main()
