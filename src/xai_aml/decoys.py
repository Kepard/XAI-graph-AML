"""Add local synthetic legitimate transactions around targets in iteration 6b.

Keep the models and explainers frozen. Path decoys (chemins) add x→y
within an hour before an existing y→u or add a→b between v→a and b→u
to create a cycle. Alternate chain and cycle decoys where both are
possible. Matched noise (bruit) adds a transfer from a neighbor of u or
v to an account that has never paid a target, within an hour before
the neighbor's contact with the target accounts.

Leave explained accounts untouched so their attributes, ports, degrees,
and absence flags stay fixed. Sample attributes from legitimate training
transactions, use minute precision and strictly earlier timestamps, and
assign label 0 and no pattern. Draw ceil(max_level * size) decoys per
target and use a prefix of that draw for each lower level.
"""

import math

import numpy as np
import pandas as pd

from xai_aml.data import CANONICAL

ATTRIBUTES = ["amount_received", "receiving_currency", "amount_paid", "payment_currency",
              "payment_format"]
KINDS = ("chemins", "bruit")
PREFIX = "leurre"


def count_at(level, size):
    """Count the decoys for a context of the given size and level."""
    return math.ceil(level * size) if level > 0 else 0


def _minute(rng, low, high):
    """Draw a uniform minute in the closed interval [low, high] with minute-aligned bounds."""
    return int(60 * rng.integers(low // 60, high // 60 + 1))


def make_decoys(frame, targets, sizes, kind, max_level, chain_window, rng):
    """Generate decoys of one kind for each target at the maximum level.

    Return canonical transaction columns plus decoy_target, decoy_rank, and
    decoy_type, and report which kinds are possible for each target.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown decoy kind: {kind}.")
    source, target = frame.source.to_numpy(), frame.target.to_numpy()
    times = frame.timestamp.to_numpy()
    row_of = {tx: i for i, tx in enumerate(frame.tx_id)}
    protected = {source[row_of[t]] for t in targets} | {target[row_of[t]] for t in targets}
    payers = set(source[np.isin(target, list(protected))])
    accounts = sorted((set(source) | set(target)) - protected)
    quiet = sorted(set(accounts) - payers)
    incoming = frame.groupby("target", sort=False).indices
    outgoing = frame.groupby("source", sort=False).indices
    donors = np.flatnonzero((frame.split == "train").to_numpy() & (frame.label == 0).to_numpy())
    start = int(times.min())
    boundaries = [int(times[(frame.split == split).to_numpy()].min())
                  for split in ("validation", "test")]
    empty = np.array([], dtype=int)

    rows, possible = [], {}
    for tx in targets:
        i = row_of[tx]
        u, v, limit = source[i], target[i], times[i]

        def prior(positions, other, exclude):
            positions = positions[times[positions] < limit]
            return positions[~np.isin(other[positions], list(exclude))]
        chains = prior(incoming.get(u, empty), source, protected)       # y→u
        if kind == "chemins":
            leaving = prior(outgoing.get(v, empty), target, protected)  # v→a
            pairs = [(a, b) for a in leaving for b in chains
                     if times[a] <= times[b] and target[a] != source[b]]
            possible[tx] = {"chaîne amont": len(chains) > 0, "cycle": len(pairs) > 0}
        else:
            contacts = np.concatenate([prior(incoming.get(w, empty), source, protected)
                                       for w in (u, v)]
                                      + [prior(outgoing.get(w, empty), target, protected)
                                         for w in (u, v)])
            possible[tx] = {"bruit": len(contacts) > 0}
        for rank in range(count_at(max_level, sizes[tx])):
            if kind == "chemins":
                use_cycle = pairs and (rank % 2 == 1 or not len(chains))
                if use_cycle:
                    a, b = pairs[rng.integers(len(pairs))]
                    pair = (target[a], source[b])
                    when = _minute(rng, times[a], times[b])
                    shape = "cycle"
                elif len(chains):
                    r = chains[rng.integers(len(chains))]
                    y = source[r]
                    x = y
                    while x == y:
                        x = accounts[rng.integers(len(accounts))]
                    pair = (x, y)
                    when = _minute(rng, max(start, times[r] - chain_window), times[r])
                    shape = "chaîne amont"
                else:
                    break
            else:
                if not len(contacts):
                    break
                c = contacts[rng.integers(len(contacts))]
                y = source[c] if source[c] not in (u, v) else target[c]
                z = y
                while z == y:
                    z = quiet[rng.integers(len(quiet))]
                pair = (y, z)
                when = _minute(rng, max(start, times[c] - chain_window), times[c])
                shape = "bruit"
            donor = frame.iloc[donors[rng.integers(len(donors))]]
            split = ("train" if when < boundaries[0] else
                     "validation" if when < boundaries[1] else "test")
            rows.append({"source": pair[0], "target": pair[1], "timestamp": when,
                         **{column: donor[column] for column in ATTRIBUTES},
                         "label": 0, "split": split, "decoy_target": tx, "decoy_rank": rank,
                         "decoy_type": shape})
    decoys = pd.DataFrame(rows, columns=["source", "target", "timestamp", *ATTRIBUTES, "label",
                                         "split", "decoy_target", "decoy_rank", "decoy_type"])
    decoys.insert(0, "tx_id", [f"{PREFIX}:{kind}:{n}" for n in range(len(decoys))])
    decoys.insert(1, "source_row", -1 - np.arange(len(decoys)))
    for side, column in (("from", "source"), ("to", "target")):
        parts = decoys[column].str.split(":", n=1, expand=True) if len(decoys) else None
        decoys[f"{side}_bank"] = parts[0] if parts is not None else []
        decoys[f"{side}_account"] = parts[1] if parts is not None else []
    return decoys[CANONICAL + ["decoy_target", "decoy_rank", "decoy_type"]], possible


def select(decoys, level, sizes):
    """Keep the first ceil(level * context size) decoys for each target."""
    keep = [rank < count_at(level, sizes[t])
            for t, rank in zip(decoys.decoy_target, decoys.decoy_rank)]
    return decoys[np.asarray(keep, dtype=bool)]


def perturbed_frame(frame, kept):
    """Append decoys to the window's transactions, preserving the original row indices."""
    return pd.concat([frame, kept[CANONICAL]], ignore_index=True)


def is_decoy(tx_id):
    return str(tx_id).startswith(PREFIX + ":")
