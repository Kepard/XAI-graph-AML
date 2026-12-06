"""Compute Cypher descriptors for every transaction in the window.

The descriptors supply M1 features and M0 rule inputs. Time query
families separately and check all degree and recency values against
an independent pandas calculation.
"""

import argparse
import json
import time

import pandas as pd

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.data import check_temporal
from xai_aml.descriptors import (DEGREES, DESCRIPTORS, RECENCY, local_descriptors,
                                 profile_descriptors, reference_descriptors)
from xai_aml.neo4j_store import Neo4jStore

CHUNK = 20_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter3.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["descriptors"]
    folder = ROOT / config["data"]["processed"]
    out = ROOT / config["output"]
    manifest = json.loads((folder / "manifest.json").read_text())
    check_temporal(manifest, config)
    frame = pd.read_parquet(folder / "transactions.parquet")
    parts, seconds, started = [], {}, time.perf_counter()
    with Neo4jStore() as store:
        for start in range(0, len(frame), CHUNK):
            values, spent = local_descriptors(store, manifest["dataset_id"],
                                              frame.tx_id.iloc[start:start + CHUNK],
                                              cfg["batch_size"], cfg["path_cap"])
            parts.append(values)
            seconds = {k: seconds.get(k, 0.0) + v for k, v in spent.items()}
            print(f"{min(start + CHUNK, len(frame)):,} / {len(frame):,} transactions, "
                  f"{time.perf_counter() - started:.0f} s", flush=True)
        # Use the most active account's last transaction for the largest history.
        busiest = frame.source.value_counts().index[0]
        probe = frame[frame.source == busiest].tx_id.iloc[-1]
        profile = {"tx_id": probe, "account_sent": int((frame.source == busiest).sum()),
                   **profile_descriptors(store, manifest["dataset_id"], probe, cfg["path_cap"])}
    data = pd.concat(parts, ignore_index=True)
    checked = time.perf_counter()
    reference = reference_descriptors(frame, data.tx_id)
    mismatched = (data[DEGREES + RECENCY].to_numpy()
                  != reference[DEGREES + RECENCY].to_numpy()).any(axis=1)
    if mismatched.any():
        raise AssertionError(f"Cypher and pandas differ for {mismatched.sum()} transactions.")
    report = {
        "dataset_id": manifest["dataset_id"], "transactions": len(data), "config": cfg,
        "seconds": seconds, "total_seconds": sum(seconds.values()),
        "milliseconds_per_transaction": {k: 1000 * v / len(data) for k, v in seconds.items()},
        "pandas_check_seconds": time.perf_counter() - checked,
        "checked_against_pandas": DEGREES + RECENCY,
        "paths_at_cap": int((data[[c for c in DESCRIPTORS if "len" in c or "paths" in c]]
                             >= cfg["path_cap"]).any(axis=1).sum()),
        "profile_busiest_account": profile,
    }
    out.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out / "descriptors.parquet", index=False)
    write_json(out / "descriptors_cost.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
