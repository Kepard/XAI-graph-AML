"""Score a transaction with five interpretable Cypher-based detection rules.

The score is the number of rules that hold (0–5). The explanation is
those rules. rule_query expresses the complete score using the shared
Cypher descriptor expressions.
"""

import pandas as pd

from xai_aml.descriptors import CYCLES, EXPRESSIONS, TARGET

RULES = {
    "fan_out": "Fan-out: the sender has paid at least d1 distinct accounts",
    "fan_in": "Fan-in: the recipient has received funds from at least d2 distinct accounts",
    "new_relation": "New relationship: no prior transfer from u to v",
    "upstream_chain": "Upstream chain: at least one earlier w→y→u path",
    "cycle": "Cycle: the transaction closes a cycle of two to four transfers",
}


def _conditions(thresholds):
    return {
        "fan_out": f"src_counterparties >= {int(thresholds['fan_out'])}",
        "fan_in": f"dst_counterparties >= {int(thresholds['fan_in'])}",
        "new_relation": "parallel = 0",
        "upstream_chain": "upstream_paths_2 >= 1",
        "cycle": " + ".join(CYCLES) + " >= 1",
    }


def rule_flags(descriptors, thresholds):
    d = descriptors
    return pd.DataFrame({
        "fan_out": d.src_counterparties >= thresholds["fan_out"],
        "fan_in": d.dst_counterparties >= thresholds["fan_in"],
        "new_relation": d.parallel == 0,
        "upstream_chain": d.upstream_paths_2 >= 1,
        "cycle": d[CYCLES].sum(axis=1) >= 1,
    }, index=d.index)[list(RULES)]


def rule_score(descriptors, thresholds):
    return rule_flags(descriptors, thresholds).sum(axis=1).astype(int)


def rule_query(thresholds):
    """Build a standalone Cypher query that scores each transaction in $ids."""
    needed = ["src_counterparties", "dst_counterparties", "parallel", "upstream_paths_2",
              *CYCLES]
    computed = ",\n     ".join(f"{EXPRESSIONS[name]} AS {name}" for name in needed)
    score = " +\n       ".join(f"CASE WHEN {condition} THEN 1 ELSE 0 END"
                               for condition in _conditions(thresholds).values())
    return TARGET + f"WITH t,\n     {computed}\nRETURN t.tx_id AS tx_id,\n       {score} AS score"
