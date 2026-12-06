"""Define named transaction groups and absences for guided explanations.

Use minutes strictly earlier than u→v to find outgoing fan-out from u
to accounts other than v, incoming transfers to u, fan-in to v from
accounts other than u, outgoing transfers from v, and prior u→v transfers.
Use E2's order for cycles v⇝u and upstream chains w→y→u.

Absences include a new relationship and a sender or recipient with
no history. Contradict them with a synthetic past transaction. UNITS
extracts evidence in Cypher and reference_units verifies it in Python.
"""

import numpy as np

from xai_aml.descriptors import _BEFORE, _INCREASING, TARGET
from xai_aml.explainers.cypher import _walks
from xai_aml.scorers import Added

GROUP_UNITS = {
    "fan_out_u": "éventail sortant de u",
    "received_u": "virements reçus par u",
    "fan_in_v": "éventail entrant vers v",
    "sent_v": "virements émis par v",
    "parallel": "virements parallèles u→v",
}
ABSENCES = {"new_relation": "relation nouvelle", "new_sender": "émetteur sans passé",
            "new_receiver": "destinataire sans passé"}


def _ids(pattern, condition=""):
    return (f"COLLECT {{ MATCH {pattern} WHERE {_BEFORE}{condition} "
            f"RETURN x.tx_id AS member ORDER BY member }}")


def _paths(start, length, limit):
    return (f"COLLECT {{ MATCH {start} ((:Account)-[:SENT]->(x:Transaction WHERE {_BEFORE})"
            f"-[:TO]->(:Account)){{{length}}} (u) WHERE {_INCREASING} "
            f"WITH [y IN x | y.tx_id] AS ids, x[-1].timestamp AS last "
            f"ORDER BY last DESC, size(ids), reduce(s = '', i IN ids | s + i + ' ') "
            f"LIMIT {limit} RETURN ids }}")


def units_query(cycles=5, chains=5):
    groups = {
        "fan_out_u": _ids("(u)-[:SENT]->(x:Transaction)-[:TO]->(w:Account)", " AND w <> v"),
        "received_u": _ids("(:Account)-[:SENT]->(x:Transaction)-[:TO]->(u)"),
        "fan_in_v": _ids("(w:Account)-[:SENT]->(x:Transaction)-[:TO]->(v)", " AND w <> u"),
        "sent_v": _ids("(v)-[:SENT]->(x:Transaction)-[:TO]->(:Account)"),
        "parallel": _ids("(u)-[:SENT]->(x:Transaction)-[:TO]->(v)"),
        "cycles": _paths("(v)", "1,3", cycles),
        "chains": _paths("(:Account)", "2", chains),
        "new_sender": f"COUNT {{ (u)-[:SENT|TO]-(x:Transaction) WHERE {_BEFORE} }} = 0",
        "new_receiver": f"COUNT {{ (v)-[:SENT|TO]-(x:Transaction) WHERE {_BEFORE} }} = 0",
    }
    return TARGET + "RETURN t.tx_id AS tx_id,\n  " + ",\n  ".join(
        f"{expression} AS {name}" for name, expression in groups.items())


def _finish(row):
    row = dict(row)
    row["new_relation"] = not row["parallel"]
    return row


def cypher_units(store, dataset_id, tx_ids, cycles=5, chains=5, batch_size=100):
    query = units_query(cycles, chains)
    out = {}
    for start in range(0, len(tx_ids), batch_size):
        for row in store.query(query, dataset=dataset_id,
                               ids=list(tx_ids[start:start + batch_size])):
            tx_id = row.pop("tx_id")
            out[tx_id] = _finish(row)
    missing = set(tx_ids) - set(out)
    if missing:
        raise ValueError(f"Transactions missing from Neo4j: {sorted(missing)[:3]}.")
    return out


def reference_units(source, target, timestamp, tx_ids, position, cycles=5, chains=5):
    """Recalculate the same units in Python on transactions that include the target."""
    source, target, timestamp = map(np.asarray, (source, target, timestamp))
    u, v, limit = source[position], target[position], timestamp[position]
    before = np.flatnonzero(timestamp < limit)
    s, d, ts = source[before], target[before], timestamp[before]
    ids = [tx_ids[i] for i in before]

    def chosen(mask):
        return sorted(ids[i] for i in np.flatnonzero(mask))

    def ordered(paths, limit_count):
        paths = [([ids[i] for i in p], ts[p[-1]]) for p in paths]
        paths.sort(key=lambda p: (-p[1], len(p[0]), "".join(i + " " for i in p[0])))
        return [p[0] for p in paths[:limit_count]]

    row = {
        "fan_out_u": chosen((s == u) & (d != v)), "received_u": chosen(d == u),
        "fan_in_v": chosen((d == v) & (s != u)), "sent_v": chosen(s == v),
        "parallel": chosen((s == u) & (d == v)),
        "cycles": ordered([p for n in (1, 2, 3) for p in _walks(s, d, ts, v, u, n)], cycles),
        "chains": ordered(_walks(s, d, ts, None, u, 2), chains),
        "new_sender": not bool(((s == u) | (d == u)).any()),
        "new_receiver": not bool(((s == v) | (d == v)).any()),
    }
    return _finish(row)


class Contradiction:
    """Construct synthetic earlier transactions for absent evidence.

    Use timestamp t − Δ with Δ in seconds. Use donor attributes and
    re-encode the timestamp. For an account with no history, alternate
    between sending to and receiving from a new account across donors.
    """

    def __init__(self, context, timestamp, delays, time_column, time_mean, time_std):
        self.u, self.v = context.edge_index[:, int(context.target_pos)].tolist()
        self.timestamp, self.delays = int(timestamp), delays
        self.column, self.mean, self.std = time_column, time_mean, time_std

    def _row(self, donor, when):
        row = np.array(donor, dtype=np.float64, copy=True)
        row[self.column] = (when / 3600 - self.mean) / self.std
        return tuple(row.tolist())

    def __call__(self, absences, donor, index):
        added = []
        for name in absences:
            if name == "relation nouvelle":
                when = self.timestamp - self.delays["source"]
                added.append(Added(self.u, self.v, when, self._row(donor, when)))
            else:
                account, fresh, side = ((self.u, -1, "source") if name == "émetteur sans passé"
                                        else (self.v, -2, "target"))
                when = self.timestamp - self.delays[side]
                pair = (account, fresh) if index % 2 == 0 else (fresh, account)
                added.append(Added(*pair, when, self._row(donor, when)))
        return added
