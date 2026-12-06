import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from xai_aml.data import ContextIndex, build_graphs
from xai_aml.descriptors import DESCRIPTORS, frame_descriptors
from xai_aml.explanation_quality import Elements, composite_fidelity, evaluate_explanations
from xai_aml.model import MultiGIN
from xai_aml.scorers import Added, M1Scorer, M2Scorer, World
from xai_aml.tabular import feature_matrix


@pytest.fixture
def m1_setup(cycle_frame):
    df = cycle_frame("fixture")
    df["label"] = [0, 1, 1, 0, 0, 1, 0, 0]
    graphs, encoder = build_graphs(df, "strict")
    graph = graphs["train"]
    rows = [frame_descriptors(graph.edge_index[0].numpy(), graph.edge_index[1].numpy(),
                              graph.timestamps.numpy(), i) for i in range(graph.num_edges)]
    descriptors = pd.DataFrame(rows).assign(tx_id=graph.tx_ids)
    matrix, _ = feature_matrix(graph, np.arange(graph.num_edges), encoder["feature_names"],
                               descriptors)
    model = HistGradientBoostingClassifier(max_iter=5, min_samples_leaf=1)
    model.fit(matrix, graph.y.numpy())
    context = ContextIndex(graph, 2, 1000, "strict").context(graph.tx_ids.index("fixture:2"))
    return M1Scorer(model, graph), context


def m2_setup(config, context):
    context.original_edge_indices = torch.arange(context.num_edges)
    context.original_node_indices = torch.arange(context.num_nodes)
    return M2Scorer(MultiGIN(context.edge_attr.shape[1], config["model"]).eval())


def test_worlds_generalise_masks_and_attribute_rows(config, context, m1_setup):
    rng = np.random.default_rng(0)
    for scorer, ctx in ((m2_setup(config, context), context), m1_setup):
        masks = rng.random((4, ctx.num_edges)) < 0.5
        rows = rng.normal(size=(3, ctx.edge_attr.shape[1]))
        expected = scorer.score(ctx, masks)
        got = scorer.score_worlds(ctx, [World(keep=m) for m in masks])
        np.testing.assert_allclose(got[1], expected[1], atol=1e-6)
        expected = scorer.score_attributes(ctx, rows)
        got = scorer.score_worlds(ctx, [World(attributes=r) for r in rows])
        np.testing.assert_allclose(got[1], expected[1], atol=1e-6)


def test_added_transaction_enters_the_descriptors(m1_setup):
    scorer, context = m1_setup
    target = int(context.target_pos)
    u, v = context.edge_index[:, target].tolist()
    before = dict(zip(DESCRIPTORS, scorer.descriptors(context)))
    limit = int(scorer.times[int(context.original_edge_indices[target])])
    added = (Added(u, v, limit - 60, ()),)
    after = dict(zip(DESCRIPTORS, scorer.descriptors(context, None, added)))
    assert after["parallel"] == before["parallel"] + 1
    assert after["src_out"] == before["src_out"] + 1 and after["src_since_last"] == 1
    # The new account adds one counterparty and creates no cycle.
    fresh = dict(zip(DESCRIPTORS, scorer.descriptors(context, None,
                                                     (Added(u, -1, limit - 60, ()),))))
    assert fresh["src_counterparties"] == before["src_counterparties"] + 1
    assert fresh["cycles_len3"] == before["cycles_len3"]


def test_added_edge_equals_a_context_built_by_hand(config, context):
    scorer = m2_setup(config, context)
    row = tuple(float(x) for x in context.edge_attr[2])
    p, logit = scorer.score_worlds(context, [World(added=(Added(3, -1, 0, row),
                                                          Added(-1, 0, 0, row)))])
    by_hand = context.clone()
    by_hand.x = torch.cat([context.x, torch.tensor([[1.0, 0.0]])])
    by_hand.edge_index = torch.cat([context.edge_index, torch.tensor([[3, 4], [4, 0]])], dim=1)
    by_hand.edge_attr = torch.cat([context.edge_attr, torch.tensor([row, row])])
    with torch.no_grad():
        out = scorer.model(by_hand)[int(context.target_pos)]
    assert logit[0] == pytest.approx(float(out[1] - out[0]), abs=1e-5)


class ToyWorldScorer:
    """p = 0.2 + 0.3·[t1 kept] + 0.1·[original column 0] − 0.15·[transaction added]."""

    def score_worlds(self, context, worlds):
        original = context.edge_attr[int(context.target_pos)].numpy()
        p = []
        for w in worlds:
            keep = np.ones(context.num_edges, bool) if w.keep is None else w.keep
            attributes = original if w.attributes is None else w.attributes
            p.append(0.2 + 0.3 * keep[1] + 0.1 * (attributes[0] == original[0])
                     - 0.15 * bool(w.added))
        p = np.array(p, dtype=float)
        return p, 10 * p


def test_composite_fidelity_undoes_and_keeps_every_kind_of_element(context):
    groups = {"heure": np.array([0]), "reste": np.array([1, 2, 3, 4, 5])}
    donors = np.full((2, 6), 9.0)

    def contradict(absences, donor, i):
        return [Added(0, 1, 0, ())] if absences else []

    scorer = ToyWorldScorer()
    (structural, mixed, empty) = evaluate_explanations(
        scorer, context, [Elements((1,)), Elements((1,), ("heure",), ("relation nouvelle",)),
                          Elements()], groups, donors, contradict)
    assert structural["p_original"] == pytest.approx(0.6)
    assert structural["fid_plus"] == pytest.approx(0.3)          # remove t1
    assert structural["fid_minus_fixed"] == pytest.approx(0.0)   # t1 and original features
    assert structural["fid_minus"] == pytest.approx(0.1)         # replace uncited time
    assert structural["gain"] == pytest.approx(10 * (0.3 - 0.1))
    assert mixed["fid_plus"] == pytest.approx(0.3 + 0.1 + 0.15)  # undo all items at once
    assert mixed["fid_minus"] == pytest.approx(0.0)
    assert empty["fid_plus"] == 0 and empty["fid_minus"] == pytest.approx(0.4)
    out = composite_fidelity(scorer, context, Elements((1,), ("heure",)), groups, donors,
                             contradict, ["relation nouvelle"], repeats=8,
                             rng=np.random.default_rng(0))
    assert out["fid_plus"] == pytest.approx(0.4)
    # The random control samples one of four transactions and one of two groups.
    assert 0.0 <= out["random_fid_plus"] <= 0.4
    assert Elements((1,), ("heure",)).union(Elements((1, 2))).size == 3
