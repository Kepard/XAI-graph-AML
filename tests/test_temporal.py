"""Check that the temporal protocol excludes future information from contexts and ports."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from xai_aml.data import (CANONICAL, ContextIndex, build_graphs, check_temporal,
                          graph_structure, strict_ports, temporal_rule)


def random_frame(n=80, accounts=10, minutes=12, seed=0):
    """Build randomly generated transactions with many timestamp ties in Neo4j export order."""
    rng = np.random.default_rng(seed)
    src, dst = rng.integers(0, accounts, n), rng.integers(0, accounts, n)
    times = np.sort(rng.integers(0, minutes, n)) * 60 + 1_662_000_000
    split = np.select([times < times[n // 2], times < times[3 * n // 4]],
                      ["train", "validation"], default="test")
    df = pd.DataFrame({
        "tx_id": [f"t:{i}" for i in range(n)], "source_row": np.arange(n),
        "source": [f"1:{a}" for a in src], "target": [f"1:{b}" for b in dst],
        "from_bank": "1", "from_account": [str(a) for a in src], "to_bank": "1",
        "to_account": [str(b) for b in dst], "timestamp": times,
        "amount_received": rng.uniform(1, 100, n), "receiving_currency": "USD",
        "amount_paid": rng.uniform(1, 100, n), "payment_currency": "USD",
        "payment_format": rng.choice(["ACH", "Cash"], n), "label": rng.integers(0, 2, n),
        "split": split,
    })
    return df[CANONICAL]


def random_graph(edges=60, nodes=12, minutes=8, seed=0):
    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, nodes, (edges, 2))
    times = rng.integers(0, minutes, edges)
    return Data(x=torch.ones(nodes, 1), edge_index=torch.tensor(pairs.T),
                edge_attr=torch.zeros(edges, 2), y=torch.zeros(edges, dtype=torch.long),
                timestamps=torch.tensor(times)), pairs, times


def reference_context(pairs, times, target, hops, rule):
    """Compute the undirected neighborhood from transactions allowed by the temporal rule."""
    limit = times[target]
    allowed = [i for i in range(len(pairs)) if i == target or rule == "retrospective"
               or (times[i] < limit if rule == "strict" else times[i] <= limit)]
    vertices = set(pairs[target].tolist())
    for _ in range(hops):
        vertices |= {int(x) for i in allowed if set(pairs[i].tolist()) & vertices
                     for x in pairs[i]}
    return sorted(i for i in allowed if set(pairs[i].tolist()) <= vertices)


@pytest.mark.parametrize("rule", ["retrospective", "strict", "inclusive"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_context_matches_brute_force(rule, seed):
    graph, pairs, times = random_graph(seed=seed)
    index = ContextIndex(graph, hops=2, max_edges=10_000, temporal=rule)
    capped = ContextIndex(graph, hops=2, max_edges=8, temporal=rule)
    for target in range(len(pairs)):
        expected = reference_context(pairs, times, target, 2, rule)
        edges, _ = index.edge_ids(target)
        assert edges == expected
        assert index.context(target).original_edge_indices.tolist() == expected
        # The cutoff excludes exactly the contexts above the limit, in full.
        assert (capped.edge_ids(target)[0] is None) == (len(expected) > 8)


def test_strict_context_contains_only_earlier_minutes():
    graph, pairs, times = random_graph(seed=3)
    strict = ContextIndex(graph, 2, 10_000, "strict")
    inclusive = ContextIndex(graph, 2, 10_000, "inclusive")
    retrospective = ContextIndex(graph, 2, 10_000)
    saw_same_minute = saw_later = False
    for target in range(len(pairs)):
        others = [i for i in strict.edge_ids(target)[0] if i != target]
        assert all(times[i] < times[target] for i in others)
        wider = [i for i in inclusive.edge_ids(target)[0] if i != target]
        assert all(times[i] <= times[target] for i in wider)
        saw_same_minute |= any(times[i] == times[target] for i in wider)
        saw_later |= any(times[i] > times[target] for i in retrospective.edge_ids(target)[0])
    # The test graph contains both cases distinguished by the context rules.
    assert saw_same_minute and saw_later


def test_strict_ports_ignore_future_transactions():
    df = random_frame(seed=4)
    full = strict_ports(df)
    for cut in (20, 40, 60):
        np.testing.assert_array_equal(strict_ports(df.iloc[:cut]), full[:cut])


def test_strict_ports_share_ties_and_match_ibm_otherwise():
    rows =[("1:a", "1:v", 0), ("1:b", "1:v", 0), ("1:c", "1:v", 60), ("1:a", "1:v", 120)]
    base = random_frame(n=4)
    tied = base.assign(source=[r[0] for r in rows], target=[r[1] for r in rows],
                       timestamp=[1_662_000_000 + r[2] for r in rows])
    # a and b first appear in the same minute and share a port. c arrives later.
    assert strict_ports(tied)[:, 0].tolist() == [0, 0, 2, 0]
    distinct = random_frame(seed=5)
    distinct["timestamp"] = 1_662_000_000 + 60 * np.arange(len(distinct))
    _, _, ibm = graph_structure(distinct)
    _, _, strict = graph_structure(distinct, "strict")
    np.testing.assert_array_equal(ibm, strict)


def test_strict_graphs_have_split_invariant_ports():
    df = random_frame(n=200, accounts=15, seed=6)
    graphs, _ = build_graphs(df, "strict")
    n = graphs["train"].num_edges
    assert torch.equal(graphs["train"].edge_attr, graphs["validation"].edge_attr[:n])
    assert graphs["validation"].tx_ids[:n] == graphs["train"].tx_ids
    # The retrospective graph uses IBM's ports regardless of the option.
    default, _ = build_graphs(df)
    explicit, _ = build_graphs(df, "retrospective")
    for split in default:
        assert torch.equal(default[split].edge_attr, explicit[split].edge_attr)


def test_temporal_configuration_is_checked():
    config = {"data": {"temporal": "strict"}}
    assert check_temporal({"temporal": "strict"}, config) == "strict"
    with pytest.raises(ValueError, match="retrospective mode"):
        check_temporal({}, config)
    with pytest.raises(ValueError, match="Unknown temporal protocol"):
        temporal_rule({"data": {"temporal": "inclusive"}})
    with pytest.raises(ValueError, match="Unknown context rule"):
        ContextIndex(random_graph()[0], 2, 10, "future")
