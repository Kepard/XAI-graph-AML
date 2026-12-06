"""Import the IBM CSV into Neo4j and verify the PyG export."""

import argparse
import json
import time

import pandas as pd
import torch

from xai_aml.common import ROOT, file_sha256, load_config, write_json
from xai_aml.data import build_graphs, read_subset, temporal_rule, window_boundaries
from xai_aml.neo4j_store import Neo4jStore
from xai_aml.patterns import match_patterns, pattern_records, pattern_summary, read_patterns


def prepare_patterns(config, frame, manifest):
    """Attach pattern ground truth to the window while keeping it separate from features."""
    path = ROOT / config["data"]["patterns"]
    sha256 = file_sha256(path)
    lines, attempts = read_patterns(path)
    boundaries = window_boundaries(config["data"])
    matches, report = match_patterns(lines, frame, boundaries[0], boundaries[-1])
    report = {"source_sha256": sha256, **report,
              "splits": pattern_summary(frame, matches, attempts)}
    records = pattern_records(matches, lines, attempts, manifest["dataset_id"], sha256)
    report["attempts_in_window"] = len(records)
    report["attempts_complete"] = sum(r["complete"] for r in records)
    return matches.merge(attempts, on="attempt"), records, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    frame, manifest = read_subset(config)
    print(manifest["splits"], flush=True)
    for split in ("train", "validation", "test"):
        stats = manifest["splits"].get(split, {})
        if not 0 < stats.get("positive", 0) < stats.get("transactions", 0):
            raise ValueError(f"The {split} split must contain both classes.")
    patterns = None
    if config["data"].get("patterns"):
        patterns = prepare_patterns(config, frame, manifest)
        print(json.dumps({k: v for k, v in patterns[2].items() if k != "splits"}), flush=True)
    started = time.perf_counter()
    with Neo4jStore() as store:
        store.import_transactions(frame, manifest)
        restored = store.fetch_transactions(manifest["dataset_id"])
        pd.testing.assert_frame_equal(frame, restored, check_dtype=False, check_exact=True)
        # Repeat the full window import to check idempotence.
        store.import_transactions(frame, manifest)
        pd.testing.assert_frame_equal(
            restored, store.fetch_transactions(manifest["dataset_id"]), check_dtype=False,
            check_exact=True,
        )
        if patterns is not None:
            store.import_patterns(patterns[1])
            store.import_patterns(patterns[1])
            stored = store.fetch_patterns(manifest["dataset_id"])
            if len(stored) != len(patterns[1]):
                raise AssertionError("The Neo4j pattern count differs from the import.")
    seconds = time.perf_counter() - started
    print(f"Verified the Neo4j round trip and reimport ({seconds:.0f} s).", flush=True)
    folder = ROOT / config["data"]["processed"]
    folder.mkdir(parents=True, exist_ok=True)
    if patterns is not None:
        # Keep ground truth in a separate file outside the training graphs.
        patterns[0].to_parquet(folder / "patterns.parquet", index=False)
        write_json(folder / "patterns.json", patterns[2])
    graphs, encoder = build_graphs(restored, temporal_rule(config))
    restored.to_parquet(folder / "transactions.parquet", index=False)
    for split, graph in graphs.items():
        torch.save(graph, folder / f"{split}.pt")
    write_json(folder / "manifest.json", manifest)
    write_json(folder / "encoder.json", encoder)
    print(f"PyG exports ready: {len(restored):,} transactions, "
          f"{graphs['test'].num_nodes:,} accounts, {graphs['test'].edge_attr.shape[1]} features.")


if __name__ == "__main__":
    main()
