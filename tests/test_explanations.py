import uuid

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch_geometric.data import Data

from xai_aml.data import ContextIndex, build_graphs, drop_edges
from xai_aml.descriptors import (DEGREES, DESCRIPTORS, RECENCY, frame_descriptors,
                                 local_descriptors, reference_descriptors)
from xai_aml.explainers.attributes import GROUPS, attribute_groups, replace_columns
from xai_aml.explainers.cypher import (cypher_candidates, reference_neighbours,
                                       reference_paths)
from xai_aml.explanation_quality import (characterization, decision, fidelity, jaccard,
                                         perturbation, shape)
from xai_aml.model import MultiGIN
from xai_aml.neo4j_store import CORRECTNESS_QUERY, Neo4jStore
from xai_aml.scorers import M1Scorer, M2Scorer
from xai_aml.tabular import feature_matrix


def all_frame_descriptors(df, cap=1000):
    rows = [frame_descriptors(df.source, df.target, df.timestamp, i, cap) for i in range(len(df))]
    return pd.DataFrame(rows, index=df.tx_id)


def test_frame_descriptors_follow_the_cypher_definition(cycle_frame):
    df = cycle_frame("fixture")
    rows = all_frame_descriptors(df)
    # Expect the same values as the Cypher queries in test_descriptors.py.
    assert rows.loc["fixture:2"].to_dict() == {
        "src_out": 1, "src_in": 2, "dst_in": 1, "dst_out": 1,
        "src_counterparties": 1, "dst_counterparties": 1, "parallel": 1,
        "cycles_len2": 0, "cycles_len3": 1, "cycles_len4": 0, "upstream_paths_2": 1,
        "src_since_last": 2, "dst_since_last": 3,
    }
    assert rows.loc["fixture:0"].to_dict() == {
        **dict.fromkeys(DESCRIPTORS, 0), "src_since_last": -1, "dst_since_last": -1}
    reference = reference_descriptors(df, df.tx_id).set_index("tx_id")
    pd.testing.assert_frame_equal(rows[DEGREES + RECENCY], reference[DEGREES + RECENCY],
                                  check_dtype=False, check_names=False)
    # Removing A→B (t0) breaks both the cycle and the chain into t2.
    kept = df.drop(index=0).reset_index(drop=True)
    after = frame_descriptors(kept.source, kept.target, kept.timestamp, 1)
    assert after["cycles_len3"] == 0 and after["upstream_paths_2"] == 0


@pytest.mark.integration
def test_frame_descriptors_match_cypher(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            for cap in (1000, 1):
                cypher, _ = local_descriptors(store, dataset_id, df.tx_id, path_cap=cap)
                pd.testing.assert_frame_equal(all_frame_descriptors(df, cap),
                                              cypher.set_index("tx_id"), check_dtype=False)
        finally:
            store.delete_dataset(dataset_id)


def test_zero_mask_equals_edge_removal(config, context):
    context.original_edge_indices = torch.arange(context.num_edges)
    context.original_node_indices = torch.arange(context.num_nodes)
    scorer = M2Scorer(MultiGIN(context.edge_attr.shape[1], config["model"]).eval())
    mask = np.array([True, False, True, False, True])
    masked, masked_logit = scorer.score(context, mask)
    removed, removed_logit = scorer.score(drop_edges(context, [1, 3]), np.ones(3))
    np.testing.assert_allclose(masked_logit, removed_logit, atol=1e-6)
    # Keep the target even when it is omitted by the mask.
    np.testing.assert_allclose(scorer.score(context, ~np.eye(5, dtype=bool)[0])[0],
                               scorer.score(context, np.ones(5))[0], atol=1e-7)
    with pytest.raises(ValueError, match="target"):
        drop_edges(context, [0])


def test_m1_scorer_rebuilds_the_feature_matrix(cycle_frame):
    df = cycle_frame("fixture")
    df["label"] = [0, 1, 1, 0, 0, 1, 0, 0]
    graphs, encoder = build_graphs(df, "strict")
    graph = graphs["train"]
    frame = pd.DataFrame({"source": graph.edge_index[0].numpy(),
                          "target": graph.edge_index[1].numpy(),
                          "timestamp": graph.timestamps.numpy(), "tx_id": graph.tx_ids})
    descriptors = all_frame_descriptors(frame).reset_index()
    everything = np.arange(graph.num_edges)
    matrix, _ = feature_matrix(graph, everything, encoder["feature_names"], descriptors)
    model = HistGradientBoostingClassifier(max_iter=5, min_samples_leaf=1)
    model.fit(matrix, graph.y.numpy())
    scorer = M1Scorer(model, graph)
    index = ContextIndex(graph, 2, 1000, "strict")
    target = graph.tx_ids.index("fixture:2")
    context = index.context(target)
    expected = model.predict_proba(feature_matrix(graph, [target], encoder["feature_names"],
                                                  descriptors)[0])[:, 1]
    np.testing.assert_array_equal(scorer.score(context, np.ones(context.num_edges))[0],
                                  expected)
    # An empty context gives the descriptors of a transaction with no history.
    alone = scorer.descriptors(context, np.eye(context.num_edges, dtype=bool)[
        int(context.target_pos)])
    assert alone == [0] * 11 + [-1, -1]


def references(df, position, k):
    args = (df.source, df.target, df.timestamp, df.tx_id.tolist(), position, k)
    return reference_neighbours(*args), reference_paths(*args)


def test_reference_explanations_on_the_cycle(cycle_frame):
    df = cycle_frame("ds")
    # Earlier transfers for t2 (C→A, minute 4) are t0 (A→B, 0), t1 (B→C, 2),
    # t4 (C→A, 1), t6 (D→C, 0), and t7 (B→D, 3), which touches neither A nor C.
    neighbours, paths = references(df, 2, 5)
    assert neighbours == ["ds:1", "ds:4", "ds:0", "ds:6"]
    # The cycle A→B→C precedes chain t6. A→B→D→C is not time-ordered.
    assert paths == {"selection": ["ds:0", "ds:1", "ds:6"], "units": [0, 2],
                     "available": [1, 1, 2]}
    neighbours, paths = references(df, 2, 2)
    assert neighbours == ["ds:1", "ds:4"] and paths["selection"] == ["ds:0", "ds:1"]
    # The selections are stable to removing a transaction outside the explanation.
    neighbours, paths = references(df, 2, 3)
    kept = df.drop(index=[5, 6, 7]).reset_index(drop=True)  # outside E1 = t1, t4, t0
    assert references(kept, 2, 3)[0] == neighbours
    kept = df.drop(index=[4, 7]).reset_index(drop=True)  # outside E2 = t0, t1, t6
    assert references(kept, 2, 3)[1]["selection"] == paths["selection"]


@pytest.mark.integration
def test_cypher_explanations_match_python(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            for k in (2, 5):
                found, seconds = cypher_candidates(store, dataset_id, df.tx_id, k, batch_size=3)
                assert set(seconds) == {"E1", "E2"}
                for position, tx_id in enumerate(df.tx_id):
                    neighbours, paths = references(df, position, k)
                    assert found[tx_id] == {"E1": neighbours, "E2": paths}
            with pytest.raises(ValueError, match="missing from Neo4j"):
                cypher_candidates(store, dataset_id, ["missing"], 5)
        finally:
            store.delete_dataset(dataset_id)


def test_attribute_groups_partition_the_target_attributes(transactions):
    _, encoder = build_graphs(transactions)
    names = encoder["feature_names"]
    groups = attribute_groups(names)
    assert list(groups) == list(GROUPS)
    assert sorted(np.concatenate(list(groups.values())).tolist()) == list(range(len(names)))
    assert [names[i] for i in groups["ports"]] == ["log_in_port", "log_out_port"]
    row, donors = np.zeros(len(names)), np.arange(2 * len(names)).reshape(2, -1) + 1.0
    rows = replace_columns(row, donors, groups["devise"])
    changed = np.flatnonzero((rows != 0).any(axis=0))
    assert changed.tolist() == sorted(groups["devise"].tolist()) and len(rows) == 2


class ToyScorer:
    """p = 0.2 + 0.3·[t1 kept] + 0.1·[t2 kept], and log-odds = 10·p."""

    def score(self, context, masks):
        masks = np.asarray(masks, dtype=bool).reshape(-1, context.num_edges)
        p = 0.2 + 0.3 * masks[:, 1] + 0.1 * masks[:, 2]
        return p, 10 * p


def test_fidelity_compares_to_random_explanations_of_the_same_size(context):
    rng = np.random.default_rng(0)
    reference, metrics, random = fidelity(ToyScorer(), context, {"a": [1], "b": [2, 3]},
                                          repeats=4, rng=rng, extra_sizes=[0])
    assert reference["p_original"] == pytest.approx(0.6)
    assert reference["p_empty"] == pytest.approx(0.2)
    assert metrics["a"]["fid_plus"] == pytest.approx(0.3)
    assert metrics["a"]["fid_minus"] == pytest.approx(0.1)
    assert metrics["b"]["fid_plus"] == pytest.approx(0.1)
    assert metrics["b"]["fid_minus_logit"] == pytest.approx(3.0)
    for size in (1, 2):
        draws = random[size]["draws"]
        assert all(len(d) == size and 0 not in d for d in draws)
        expected = np.mean([0.3 * (1 in d) + 0.1 * (2 in d) for d in draws])
        assert random[size]["fid_plus"] == pytest.approx(expected)
    assert random[0]["fid_plus"] == 0 and random[0]["fid_minus"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="target"):
        fidelity(ToyScorer(), context, {"a": [0, 1]}, repeats=1, rng=rng)
    assert decision(0.9, 0.95, 0.4, 0.5) == {"detected": True, "alert_lost_on_removal": True,
                                             "alert_kept_alone": True}
    assert not any(decision(0.3, 0.9, 0.1, 0.5).values())
    assert characterization(0.5, 0.5) == pytest.approx(0.5)
    assert characterization(-0.2, 0.1) == 0.0


def star(edges, target=0, y=None):
    return Data(edge_index=torch.tensor(edges).T, target_pos=torch.tensor([target]),
                y=torch.tensor(y if y is not None else [0] * len(edges)))


def test_shapes_name_cycles_fans_and_upstream_chains():
    # Target 0→1 is at position 0.
    cycle = star([(0, 1), (1, 2), (2, 0), (3, 4)])
    assert shape(cycle, [1, 2]) == {"accounts": 3, "connected": True, "shape": "cycle"}
    assert shape(cycle, [1, 3])["connected"] is False
    fan = star([(0, 1), (0, 2), (0, 3), (5, 0)])
    assert shape(fan, [1, 2])["shape"] == "éventail"
    assert shape(fan, [1, 3])["shape"] == "chaîne amont"
    assert shape(fan, [1])["shape"] == "aucun"
    assert jaccard([1, 2], [2, 3]) == pytest.approx(1 / 3) and jaccard([], []) == 1.0


def test_perturbation_removes_licit_transactions_outside_the_explanation():
    context = star([(0, 1)] * 23, y=[0] * 20 + [1] * 3)
    rng = np.random.default_rng(0)
    for _ in range(20):
        removed = perturbation(context, [1, 2], 0.05, rng)
        assert len(removed) == 1 and set(removed).isdisjoint({0, 1, 2, 20, 21, 22})
    assert perturbation(star([(0, 1), (1, 2)], y=[0, 1]), [], 0.05, rng) is None


@pytest.mark.integration
def test_explanations_saved_in_batch_and_correctness_query(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    ids = df.tx_id.tolist()
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            store.import_patterns([{"id": f"{dataset_id}:p", "dataset_id": dataset_id,
                                    "attempt": 0, "type": "CYCLE",
                                    "tx_ids": [ids[0], ids[1], ids[2], ids[5]],
                                    "lines": [1, 2, 3, 4]}])
            base = {"dataset_id": dataset_id, "run": "test", "target_tx_id": ids[2],
                    "metrics": {"fid_plus": 0.5}}
            records = [{**base, "id": f"{dataset_id}:E1", "strategy": "E1",
                        "selected_tx_ids": [ids[0], ids[6]], "selected_scores": [0.9, 0.1]},
                       {**base, "id": f"{dataset_id}:E5", "strategy": "E5",
                        "selected_tx_ids": [], "attributes": ["montant"]}]
            store.save_explanations(records)
            store.save_explanations(records)  # Check idempotence by checking for duplicate relationships.
            rows = {r["id"]: r for r in store.query(CORRECTNESS_QUERY, dataset=dataset_id,
                                                     run="test")}
            # Earlier pattern members are t0 and t1. t5 follows the target.
            assert rows[f"{dataset_id}:E1"] == {"id": f"{dataset_id}:E1", "size": 2,
                                                "hits": 1, "prior_mates": 2}
            assert rows[f"{dataset_id}:E5"]["size"] == 0
            saved = store.fetch_explanation(f"{dataset_id}:E1")
            assert saved["selected_tx_ids"] == [ids[0], ids[6]] and saved["strategy"] == "E1"
            assert store.fetch_explanation(f"{dataset_id}:E5")["attributes"] == ["montant"]
        finally:
            store.delete_dataset(dataset_id)
