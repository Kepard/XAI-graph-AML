"""Describe the sample's local transaction neighborhoods using Cypher.

Sample all positives and a random set of negatives per split. Compute
degrees, distinct counterparties, parallel transfers, cycles, and upstream
paths from strictly earlier transactions. Verify against pandas, summarize
by class and pattern, and measure query cost.
"""

import argparse
import json
import platform

import numpy as np
import pandas as pd
import torch
from explanation_report import display_name

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.data import ContextIndex, check_temporal
from xai_aml.descriptors import (CYCLES, DEGREES, DESCRIPTORS, RECENCY, local_descriptors,
                                 profile_descriptors, reference_descriptors)
from xai_aml.neo4j_store import Neo4jStore
from xai_aml.patterns import PATTERN_TYPES

SPLITS = ("train", "validation", "test")


def choose_sample(frame, negatives, rng):
    parts = []
    for split in SPLITS:
        part = frame[frame.split == split]
        negative = part[part.label == 0]
        chosen = np.sort(rng.choice(len(negative), min(negatives, len(negative)), replace=False))
        parts += [part[part.label == 1], negative.iloc[chosen]]
    return pd.concat(parts)[["tx_id", "split", "label"]].reset_index(drop=True)


def context_edges(folder, sample, config, temporal):
    """Count context transactions excluding the target, returning NaN above the cutoff."""
    sizes = {}
    for split in SPLITS:
        graph = torch.load(folder / f"{split}.pt", weights_only=False)
        index = ContextIndex(graph, config["model"]["layers"],
                             config["training"]["max_context_edges"], temporal)
        position = {tx_id: i for i, tx_id in enumerate(graph.tx_ids)}
        for tx_id in sample.tx_id[sample.split == split]:
            edges, _ = index.edge_ids(position[tx_id])
            sizes[tx_id] = np.nan if edges is None else len(edges) - 1
    return sample.tx_id.map(sizes)


def summarize(data, cap):
    groups = ["négatif", "hors motif", *PATTERN_TYPES]
    summary = {}
    for group in groups:
        part = data[data.group == group]
        if part.empty:
            continue
        summary[group] = {
            "n": len(part),
            "median": {c: float(part[c].median()) for c in DEGREES + ["context_edges"]},
            "share_nonzero": {c: float((part[c] > 0).mean())
                              for c in ["parallel", *CYCLES, "upstream_paths_2"]},
            "share_any_cycle": float((part[CYCLES].sum(axis=1) > 0).mean()),
            "share_paths_at_cap": float((part[CYCLES + ["upstream_paths_2"]] >= cap)
                                        .any(axis=1).mean()),
            "upstream_median": float(part.upstream_paths_2.median()),
            "context_excluded": float(part.context_edges.isna().mean()),
        }
    return summary


def table(summary):
    header = ("| Group | n | Sender out-degree | Recipient in-degree | "
              "Sender / recipient counterparties | Prior parallel transfer ≥ 1 | Cycle ≥ 1 | "
              "Upstream path ≥ 1 | Context | Context above cutoff |")
    rows = [header, "|" + "---|" * 10]
    for group, s in summary.items():
        m = s["median"]
        context = "—" if np.isnan(m["context_edges"]) else f"{m['context_edges']:.0f}"
        rows.append(
            f"| {display_name(group)} | {s['n']} | {m['src_out']:.0f} | {m['dst_in']:.0f} | "
            f"{m['src_counterparties']:.0f} / {m['dst_counterparties']:.0f} | "
            f"{s['share_nonzero']['parallel']:.0%} | {s['share_any_cycle']:.0%} | "
            f"{s['share_nonzero']['upstream_paths_2']:.0%} | {context} | "
            f"{s['context_excluded']:.0%} |")
    return "\n".join(rows) + "\n\nValues are medians except for percentage columns."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter2.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["descriptors"]
    folder = ROOT / config["data"]["processed"]
    out = ROOT / config["output"]
    manifest = json.loads((folder / "manifest.json").read_text())
    temporal = check_temporal(manifest, config)
    frame = pd.read_parquet(folder / "transactions.parquet")
    sample = choose_sample(frame, cfg["negatives_per_split"], np.random.default_rng(config["seed"]))
    print(f"Sample: {len(sample)} transactions, including {int(sample.label.sum())} positives",
          flush=True)
    with Neo4jStore() as store:
        values, seconds = local_descriptors(store, manifest["dataset_id"], sample.tx_id,
                                            cfg["batch_size"], cfg["path_cap"])
        data = sample.merge(values, on="tx_id", validate="one_to_one")
        # Independently verify Cypher degree features against pandas.
        reference = reference_descriptors(frame, data.tx_id)
        mismatched = (data[DEGREES + RECENCY].to_numpy()
                      != reference[DEGREES + RECENCY].to_numpy()).any(axis=1)
        if mismatched.any():
            raise AssertionError(f"Cypher and pandas degrees or recency differ on {mismatched.sum()} transactions.")
        load = data.dst_out + data.src_in
        cases = {"le plus connecté": data.tx_id[load.idxmax()],
                 "médian": data.tx_id[(load - load.median()).abs().idxmin()]}
        profiles = {name: {"tx_id": tx_id,
                           **profile_descriptors(store, manifest["dataset_id"], tx_id,
                                                 cfg["path_cap"])}
                    for name, tx_id in cases.items()}
    data["context_edges"] = context_edges(folder, data, config, temporal)
    patterns = pd.read_parquet(folder / "patterns.parquet")[["tx_id", "pattern_type"]]
    data = data.merge(patterns, on="tx_id", how="left", validate="one_to_one")
    data["group"] = np.where(data.label == 0, "négatif",
                             data.pattern_type.fillna("hors motif"))
    summary = summarize(data, cfg["path_cap"])
    report = {
        "dataset_id": manifest["dataset_id"], "temporal": temporal, "config": cfg,
        "sample": {"transactions": len(data), "positive": int(data.label.sum())},
        "degrees_checked_against_pandas": True,
        "seconds": seconds,
        "milliseconds_per_transaction": {k: 1000 * v / len(data) for k, v in seconds.items()},
        "profiles": profiles, "summary": summary,
        "versions": {"python": platform.python_version()},
    }
    out.mkdir(parents=True, exist_ok=True)
    data[["tx_id", "split", "label", "group", *DESCRIPTORS, "context_edges"]].to_parquet(
        out / "descriptors.parquet", index=False)
    write_json(out / "descriptors.json", report)
    markdown = table(summary)
    (out / "descriptors.md").write_text(markdown + "\n")
    print(json.dumps({"seconds": seconds, "profiles": profiles}, indent=2, ensure_ascii=False))
    print(markdown)


if __name__ == "__main__":
    main()
