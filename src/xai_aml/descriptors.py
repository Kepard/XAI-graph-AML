"""Compute local transaction neighborhood features in Neo4j with Cypher.

All descriptors use minutes strictly earlier than the target. Query
families are timed separately. Degrees count each account's transactions,
distinct partners, and parallel transfers. Cycles count v→…→u paths of
one to three transfers. Upstream counts w→y→u chains. Recency measures
whole minutes since each account's last transaction.

Paths use distinct transactions in timestamp order. Timestamp ties are
allowed because the events cannot be ordered within a minute. The path_cap
limits the cost for highly connected accounts.
"""

import time

import numpy as np
import pandas as pd

DEGREES = ["src_out", "src_in", "dst_in", "dst_out", "src_counterparties",
           "dst_counterparties", "parallel"]
CYCLES = ["cycles_len2", "cycles_len3", "cycles_len4"]
UPSTREAM = ["upstream_paths_2"]
RECENCY = ["src_since_last", "dst_since_last"]
FAMILIES = {"degrees": DEGREES, "cycles": CYCLES, "upstream": UPSTREAM, "recency": RECENCY}
DESCRIPTORS = DEGREES + CYCLES + UPSTREAM + RECENCY

# The Cypher expressions use the target t and its endpoints u and v.
TARGET = """
UNWIND $ids AS id
MATCH (u:Account)-[:SENT]->(t:Transaction {dataset_id: $dataset, tx_id: id})-[:TO]->(v:Account)
"""
_BEFORE = "x.timestamp < t.timestamp"
_INCREASING = "all(i IN range(0, size(x) - 2) WHERE x[i].timestamp <= x[i + 1].timestamp)"


def _paths(start, end, length):
    """Match time-ordered paths of the given length from start to end before the target."""
    return (f"COUNT {{ MATCH {start} ((:Account)-[:SENT]->(x:Transaction WHERE {_BEFORE})"
            f"-[:TO]->(:Account)){{{length}}} {end} WHERE {_INCREASING} "
            f"RETURN 1 AS hit LIMIT $cap }}")


def _since_last(account):
    """Return minutes since the account's last earlier transaction, or −1 with no history."""
    return (f"coalesce((t.timestamp - COLLECT {{ MATCH ({account})-[:SENT|TO]-(x:Transaction) "
            f"WHERE {_BEFORE} RETURN x.timestamp AS ts ORDER BY ts DESC LIMIT 1 }}[0]) / 60, -1)")


EXPRESSIONS = {
    "src_out": f"COUNT {{ (u)-[:SENT]->(x:Transaction) WHERE {_BEFORE} }}",
    "src_in": f"COUNT {{ (x:Transaction)-[:TO]->(u) WHERE {_BEFORE} }}",
    "dst_in": f"COUNT {{ (x:Transaction)-[:TO]->(v) WHERE {_BEFORE} }}",
    "dst_out": f"COUNT {{ (v)-[:SENT]->(x:Transaction) WHERE {_BEFORE} }}",
    "src_counterparties": (f"COUNT {{ MATCH (u)-[:SENT]->(x:Transaction)-[:TO]->(w:Account) "
                           f"WHERE {_BEFORE} RETURN DISTINCT w }}"),
    "dst_counterparties": (f"COUNT {{ MATCH (w:Account)-[:SENT]->(x:Transaction)-[:TO]->(v) "
                           f"WHERE {_BEFORE} RETURN DISTINCT w }}"),
    "parallel": f"COUNT {{ (u)-[:SENT]->(x:Transaction)-[:TO]->(v) WHERE {_BEFORE} }}",
    # A path v→…→u of n transfers closes an n + 1 transaction cycle with the target.
    **{f"cycles_len{n + 1}": _paths("(v)", "(u)", n) for n in (1, 2, 3)},
    "upstream_paths_2": _paths("(:Account)", "(u)", 2),
    "src_since_last": _since_last("u"),
    "dst_since_last": _since_last("v"),
}


def family_query(names):
    return TARGET + "RETURN t.tx_id AS tx_id,\n  " + ",\n  ".join(
        f"{EXPRESSIONS[name]} AS {name}" for name in names)


QUERIES = {family: family_query(names) for family, names in FAMILIES.items()}


def local_descriptors(store, dataset_id, tx_ids, batch_size=200, path_cap=1000):
    """Return the descriptors and cumulative time in seconds for each query family."""
    tx_ids = list(tx_ids)
    parts = {family: [] for family in QUERIES}
    seconds = dict.fromkeys(QUERIES, 0.0)
    for start in range(0, len(tx_ids), batch_size):
        ids = tx_ids[start:start + batch_size]
        for family, query in QUERIES.items():
            started = time.perf_counter()
            parts[family].extend(store.query(query, dataset=dataset_id, ids=ids, cap=path_cap))
            seconds[family] += time.perf_counter() - started
    frame = pd.DataFrame({"tx_id": tx_ids})
    for family, rows in parts.items():
        found = pd.DataFrame(rows, columns=["tx_id", *FAMILIES[family]])
        frame = frame.merge(found, on="tx_id", how="left", validate="one_to_one")
    if frame[DESCRIPTORS].isna().any().any():
        raise ValueError("Neo4j is missing a requested transaction.")
    return frame[["tx_id", *DESCRIPTORS]].astype({c: "int64" for c in DESCRIPTORS}), seconds


def profile_descriptors(store, dataset_id, tx_id, path_cap=1000):
    """Profile each query family on one transaction and report database hits and duration."""
    return {family: store.profile(query, dataset=dataset_id, ids=[tx_id], cap=path_cap)
            for family, query in QUERIES.items()}


def reference_descriptors(frame, tx_ids):
    """Independently recompute the Cypher degree and recency features with pandas.

    Sort each account's transactions by minute and track distinct counterparties
    cumulatively before each cutoff.
    """
    def index(by, other):
        ordered = frame.sort_values("timestamp", kind="stable")
        out = {}
        for key, part in ordered.groupby(by, sort=False):
            first = ~pd.Series(part[other].to_numpy()).duplicated().to_numpy()
            out[key] = (part.timestamp.to_numpy(), np.concatenate([[0], np.cumsum(first)]))
        return out
    sent, received = index("source", "target"), index("target", "source")
    pairs = {key: np.sort(part.timestamp.to_numpy())
             for key, part in frame.groupby(["source", "target"], sort=False)}
    incident = pd.concat([frame[["source", "timestamp"]].set_axis(["account", "timestamp"], axis=1),
                          frame[["target", "timestamp"]].set_axis(["account", "timestamp"], axis=1)])
    times = {key: np.sort(part.to_numpy()) for key, part in incident.groupby("account").timestamp}
    empty = (np.array([], dtype=np.int64), np.array([0]))

    def before(table, account, limit):
        stamps, distinct = table.get(account, empty)
        k = int(np.searchsorted(stamps, limit, side="left"))
        return k, int(distinct[k])

    def since_last(account, limit):
        stamps = times[account]
        k = int(np.searchsorted(stamps, limit, side="left"))
        return (int(limit - stamps[k - 1]) // 60) if k else -1

    targets = frame.set_index("tx_id").loc[list(tx_ids)]
    rows = []
    for tx_id, u, v, limit in zip(targets.index, targets.source, targets.target,
                                  targets.timestamp):
        src_out, src_cp = before(sent, u, limit)
        dst_in, dst_cp = before(received, v, limit)
        rows.append((tx_id, src_out, before(received, u, limit)[0], dst_in,
                     before(sent, v, limit)[0], src_cp, dst_cp,
                     int(np.searchsorted(pairs[(u, v)], limit)),
                     since_last(u, limit), since_last(v, limit)))
    return pd.DataFrame(rows, columns=["tx_id", *DEGREES, *RECENCY])


class _Paths:
    """Count paths of distinct, time-ordered transactions by walking backward."""

    def __init__(self, source, target, timestamp):
        self.source, self.timestamp = source, timestamp
        self.into, self.pair = {}, {}
        for i in np.argsort(timestamp, kind="stable").tolist():
            self.into.setdefault(target[i], []).append(i)
            self.pair.setdefault((source[i], target[i]), []).append(i)
        self.times = {key: timestamp[edges] for key, edges in self.into.items()}
        self.pair_times = {key: timestamp[edges] for key, edges in self.pair.items()}

    def _last_step(self, start, account, latest, used):
        """Return candidate transactions into account at or before latest."""
        key, edges, times = ((account, self.into, self.times) if start is None
                             else ((start, account), self.pair, self.pair_times))
        if key not in edges:
            return 0
        n = int(np.searchsorted(times[key], latest, side="right"))
        return n - sum(1 for i in used if i in edges[key][:n])

    def count(self, start, end, length, cap):
        """Count paths of the given length from start (any account if None) to end."""
        total = 0

        def walk(account, depth, latest, used):
            nonlocal total
            if depth == 1:
                total += self._last_step(start, account, latest, used)
                return total >= cap
            edges = self.into.get(account, [])
            n = int(np.searchsorted(self.times.get(account, []), latest, side="right"))
            for i in edges[:n]:
                if i not in used and walk(self.source[i], depth - 1, self.timestamp[i],
                                          used | {i}):
                    return True
            return False

        walk(end, length, np.inf, frozenset())
        return min(total, cap)


def frame_descriptors(source, target, timestamp, position, cap=1000):
    """Recompute the 13 descriptors for the target transaction at position.

    Match the Cypher expressions using earlier minutes, distinct time-ordered
    transactions, counts capped at cap, and recency in whole minutes. The
    arrays describe a transaction set, such as a perturbed context, including
    the target.
    """
    source, target, timestamp = map(np.asarray, (source, target, timestamp))
    u, v, limit = source[position], target[position], timestamp[position]
    before = timestamp < limit
    s, d, ts = source[before], target[before], timestamp[before]
    out = {
        "src_out": int((s == u).sum()), "src_in": int((d == u).sum()),
        "dst_in": int((d == v).sum()), "dst_out": int((s == v).sum()),
        "src_counterparties": len(set(d[s == u].tolist())),
        "dst_counterparties": len(set(s[d == v].tolist())),
        "parallel": int(((s == u) & (d == v)).sum()),
    }
    paths = _Paths(s.tolist(), d.tolist(), ts)
    for n in (1, 2, 3):
        out[f"cycles_len{n + 1}"] = paths.count(v, u, n, cap)
    out["upstream_paths_2"] = paths.count(None, u, 2, cap)
    for name, account in (("src_since_last", u), ("dst_since_last", v)):
        stamps = ts[(s == account) | (d == account)]
        out[name] = int(limit - stamps.max()) // 60 if len(stamps) else -1
    return {name: out[name] for name in DESCRIPTORS}
