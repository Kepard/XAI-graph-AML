"""Compare candidate windows before training.

Report volume, positives by split and pattern, ground-truth matching,
and hop-context coverage by size cutoff and temporal rule. This study
does not write to Neo4j.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from xai_aml.common import ROOT, file_sha256, load_config, write_json
from xai_aml.data import (ContextIndex, assign_splits, canonical_frame, read_window,
                          window_boundaries)
from xai_aml.patterns import PATTERN_TYPES, match_patterns, pattern_summary, read_patterns

VISIBLE = {"train": ["train"], "validation": ["train", "validation"],
           "test": ["train", "validation", "test"]}


def boundaries_for(window, fractions):
    if "train_end" in window:
        return window_boundaries(window)
    start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
    cuts = np.cumsum(fractions)[:2]
    middle = [(start + (end - start) * c).floor("min") for c in cuts]
    return [start, *middle, end]


def context_sizes(df, split, hops, cap, negatives, rng, rules, attempts=None):
    """Compute context sizes or record cutoff violations for positives and sampled negatives.

    For each rule, keep sizes by class. In retrospective mode measure
    later and same-minute context edges. For pattern positives, count
    other members of the same pattern present in context.
    """
    part = df[df.split.isin(VISIBLE[split])].reset_index(drop=True)
    codes, accounts = pd.factorize(pd.concat([part.source, part.target], ignore_index=True))
    edges = torch.tensor(np.stack([codes[:len(part)], codes[len(part):]]), dtype=torch.long)
    times = part.timestamp.to_numpy()
    graph = Data(x=torch.ones(len(accounts), 1), edge_index=edges,
                 timestamps=torch.tensor(times))
    targets = part.index[part.split.eq(split)]
    labels = part.label.to_numpy()
    positive = targets[labels[targets] == 1].to_numpy()
    negative = targets[labels[targets] == 0].to_numpy()
    negative = rng.choice(negative, min(negatives, len(negative)), replace=False)
    attempt = (part.tx_id.map(attempts).fillna(-1).astype(int).to_numpy()
               if attempts is not None else np.full(len(part), -1))
    results = {}
    for rule in rules:
        index = ContextIndex(graph, hops, cap, rule)
        sizes, later, same_minute, pattern = {}, {}, {}, []
        for name, chosen in (("positive", positive), ("negative", negative)):
            values, late, same = [], [], []
            for i in chosen:
                ids, _ = index.edge_ids(int(i))
                values.append(np.inf if ids is None else len(ids))
                if ids is None:
                    continue
                others = np.array([j for j in ids if j != i], dtype=np.int64)
                if len(others):
                    late.append(float((times[others] > times[i]).mean()))
                    same.append(float((times[others] == times[i]).mean()))
                if name == "positive" and attempt[i] >= 0:
                    mates = others[attempt[others] == attempt[i]]
                    pattern.append((len(mates), int((times[mates] > times[i]).sum())))
            sizes[name] = np.array(values, dtype=float)
            later[name], same_minute[name] = late, same
        results[rule] = {"sizes": sizes, "later": later, "same_minute": same_minute,
                         "pattern": pattern, "pattern_positives": int((attempt[positive] >= 0).sum())}
    return results


def coverage(sizes, caps):
    out = {}
    for name, values in sizes.items():
        finite = values[np.isfinite(values)]
        out[name] = {
            "n": len(values),
            "median_edges_within_largest_cap": float(np.median(finite)) if len(finite) else None,
            **{f"excluded_above_{c}": float((values > c).mean()) if len(values) else None
               for c in caps},
        }
    return out


def temporal_profile(result):
    """Summarize context measurements for a rule at the largest size cutoff."""
    def mean(values):
        return float(np.mean(values)) if values else None
    pattern = np.array(result["pattern"], dtype=float).reshape(-1, 2)
    mates, late = pattern[:, 0], pattern[:, 1]
    return {
        "mean_share_later": {k: mean(v) for k, v in result["later"].items()},
        "mean_share_same_minute": {k: mean(v) for k, v in result["same_minute"].items()},
        "pattern_positives": result["pattern_positives"],
        "pattern_positives_within_cap": len(pattern),
        "pattern_positives_with_mates": float((mates > 0).mean()) if len(pattern) else None,
        "pattern_mates_median": float(np.median(mates)) if len(pattern) else None,
        "pattern_mates_share_later": float(late.sum() / mates.sum()) if mates.sum() else None,
    }


def global_match(path, lines, digest):
    """Match pattern lines against the full source and verify that matches are illicit."""
    parts = [chunk[chunk["Is Laundering"] == "1"]
             for chunk in pd.read_csv(path, dtype=str, chunksize=500_000)]
    raw = pd.concat(parts, ignore_index=True)
    frame = canonical_frame(raw)
    frame["tx_id"] = [f"{digest[:16]}:positive{i}" for i in range(len(frame))]
    frame["split"] = "all"
    start = pd.Timestamp(lines.timestamp.min(), unit="s")
    end = pd.Timestamp(lines.timestamp.max() + 60, unit="s")
    _, report = match_patterns(lines, frame, start, end)
    return report


def study(window, config, lines, attempts, digest, rng):
    started = time.perf_counter()
    boundaries = boundaries_for(window, config["split_fractions"])
    df, _ = read_window(ROOT / config["source"], boundaries[0], boundaries[-1], digest)
    df = assign_splits(df, boundaries)
    matches, report = match_patterns(lines, df, boundaries[0], boundaries[-1])
    summary = pattern_summary(df, matches, attempts)
    result = {
        "name": window["name"],
        "boundaries": [str(b) for b in boundaries],
        "transactions": len(df), "positive": int(df.label.sum()),
        "accounts": int(pd.concat([df.source, df.target]).nunique()),
        "patterns": report, "splits": {},
    }
    caps = config["context_caps"]
    rules = config.get("context_rules", ["retrospective"])
    attempt_of = dict(zip(matches.tx_id, matches.attempt))
    for split in ("train", "validation", "test"):
        part = df[df.split == split]
        measured = context_sizes(df, split, config["hops"], max(caps),
                                 config["negatives_per_split"], rng, rules, attempt_of)
        result["splits"][split] = {
            "transactions": len(part), "positive": int(part.label.sum()),
            "prevalence": float(part.label.mean()) if len(part) else None,
            **summary[split],
            "contexts": {rule: {"coverage": coverage(m["sizes"], caps), **temporal_profile(m)}
                         for rule, m in measured.items()},
        }
    result["seconds"] = time.perf_counter() - started
    return result


def table(results, caps):
    cap = caps[0]
    header = ("| Window | Context | Transactions | Positives (train / val / test) | "
              f"Pattern matches | Excluded test positives > {cap} | Excluded test negatives > {cap} | "
              "Motifs en test |")
    rows = [header, "|" + "---|" * 8]
    for r in results:
        s = r["splits"]
        types = s["test"]["by_type"]
        present = sum(types[t] > 0 for t in PATTERN_TYPES)
        rate = r["patterns"]["match_rate"]
        for rule, measured in s["test"]["contexts"].items():
            excluded = measured["coverage"]
            rows.append(
                f"| {r['name']} | {rule} | {r['transactions']:,} | "
                f"{s['train']['positive']} / {s['validation']['positive']} / "
                f"{s['test']['positive']} | "
                f"{'—' if rate is None else f'{rate:.1%}'} | "
                f"{excluded['positive'][f'excluded_above_{cap}']:.0%} | "
                f"{excluded['negative'][f'excluded_above_{cap}']:.0%} | "
                f"{present} / {len(PATTERN_TYPES)} |")
    return "\n".join(rows)


def temporal_table(results):
    """Summarize temporal rules on test contexts within the largest cutoff."""
    def pct(value):
        return "—" if value is None else f"{value:.0%}"
    header = ("| Window | Context | Median size + / − | Share of future transactions + / − | "
              "Same-minute share + / − | Pattern positives with at least one visible pattern member | "
              "Pattern transactions (median) | share occurring later |")
    rows = [header, "|" + "---|" * 8]
    for r in results:
        for rule, m in r["splits"]["test"]["contexts"].items():
            c = m["coverage"]
            later, same = m["mean_share_later"], m["mean_share_same_minute"]
            rows.append(
                f"| {r['name']} | {rule} | "
                f"{c['positive']['median_edges_within_largest_cap']:.0f} / "
                f"{c['negative']['median_edges_within_largest_cap']:.0f} | "
                f"{pct(later['positive'])} / {pct(later['negative'])} | "
                f"{pct(same['positive'])} / {pct(same['negative'])} | "
                f"{pct(m['pattern_positives_with_mates'])} | "
                f"{'—' if m['pattern_mates_median'] is None else f'{m['pattern_mates_median']:.0f}'} | "
                f"{pct(m['pattern_mates_share_later'])} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/window_study.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    rng = np.random.default_rng(config["seed"])
    digest = file_sha256(ROOT / config["source"])
    lines, attempts = read_patterns(ROOT / config["patterns"])
    overall = global_match(ROOT / config["source"], lines, digest)
    print(f"Pattern matches in the full dataset: {overall['matched']} / {overall['lines_total']} lines, "
          f"{overall['positives_unclassified']} positives outside patterns out of "
          f"{overall['positives_in_window']}", flush=True)
    results = []
    for window in config["windows"]:
        result = study(window, config, lines, attempts, digest, rng)
        results.append(result)
        print(f"{window['name']}: {result['transactions']:,} transactions, "
              f"{result['positive']} positives, {result['seconds']:.0f} s", flush=True)
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    markdown = table(results, config["context_caps"])
    if len(config.get("context_rules", ["retrospective"])) > 1:
        markdown += "\n\n" + temporal_table(results)
    write_json(out / "window_study.json", {
        "source_sha256": digest, "patterns_sha256": file_sha256(ROOT / config["patterns"]),
        "config": config, "global_match": overall, "windows": results,
    })
    (out / "window_study.md").write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
