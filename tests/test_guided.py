import uuid

import numpy as np
import pytest

from xai_aml.explainers.guided import (Candidate, best_singles, candidates, guided_explanation,
                                       redundancy_check)
from xai_aml.explainers.units import Contradiction, cypher_units, reference_units
from xai_aml.explanation_quality import Elements
from xai_aml.neo4j_store import Neo4jStore


def units_of(df, position):
    return reference_units(df.source, df.target, df.timestamp, df.tx_id.tolist(), position)


def test_reference_units_on_the_cycle(cycle_frame):
    df = cycle_frame("ds")
    # Earlier transfers for t2 (C→A, minute 4) are t0, t1, t4, t6, and t7.
    assert units_of(df, 2) == {
        "fan_out_u": [], "received_u": ["ds:1", "ds:6"], "fan_in_v": [], "sent_v": ["ds:0"],
        "parallel": ["ds:4"], "cycles": [["ds:0", "ds:1"]], "chains": [["ds:0", "ds:1"]],
        "new_sender": False, "new_receiver": False, "new_relation": False}
    first = units_of(df, 0)  # No history is available at minute 0.
    assert first["new_relation"] and first["new_sender"] and first["new_receiver"]
    assert not any(first[key] for key in ("received_u", "sent_v", "cycles", "chains"))


@pytest.mark.integration
def test_cypher_units_match_python(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            found = cypher_units(store, dataset_id, df.tx_id.tolist(), batch_size=3)
            for position, tx_id in enumerate(df.tx_id):
                assert found[tx_id] == units_of(df, position)
            with pytest.raises(ValueError, match="missing from Neo4j"):
                cypher_units(store, dataset_id, ["missing"])
        finally:
            store.delete_dataset(dataset_id)


def test_contradictions_add_earlier_transactions(context):
    contradict = Contradiction(context, 36_000, {"source": 720, "target": 600}, 0, 0.0, 1.0)
    donor = np.arange(6, dtype=float)
    (relation,) = contradict(["relation nouvelle"], donor, 0)
    assert (relation.source, relation.target, relation.timestamp) == (0, 1, 36_000 - 720)
    assert relation.attributes[0] == pytest.approx((36_000 - 720) / 3600)
    assert relation.attributes[1:] == (1.0, 2.0, 3.0, 4.0, 5.0)
    out, back = contradict(["émetteur sans passé"], donor, 0), contradict(
        ["émetteur sans passé"], donor, 1)
    assert (out[0].source, out[0].target) == (0, -1) and (back[0].source, back[0].target) == (-1, 0)
    (receiver,) = contradict(["destinataire sans passé"], donor, 0)
    assert (receiver.source, receiver.target, receiver.timestamp) == (1, -2, 36_000 - 600)


class ToyLogitScorer:
    """log-odds = 2·[t1] + 1·[t2] + 3·[colonne 0 d'origine] − 2·[ajout] ; p = log-odds / 10."""

    def score_worlds(self, context, worlds):
        original = context.edge_attr[int(context.target_pos)].numpy()
        logit = []
        for w in worlds:
            keep = np.ones(context.num_edges, bool) if w.keep is None else w.keep
            attributes = original if w.attributes is None else w.attributes
            logit.append(2.0 * keep[1] + keep[2] + 3.0 * (attributes[0] == original[0])
                         - 2.0 * bool(w.added))
        logit = np.array(logit)
        return logit / 10, logit


def toy_search(context, budget, variant, sufficiency=None):
    groups = {"heure": np.array([0]), "reste": np.array([1, 2, 3, 4, 5])}
    donors = np.full((2, 6), 9.0)
    options = [Candidate("unité 1-2", "unité", Elements((1, 2))),
               Candidate("heure", "attribut", Elements(attributes=("heure",))),
               *[Candidate(f"transaction {i}", "transaction", Elements((i,))) for i in (1, 2, 3)]]
    if variant == "G-structure":
        options = [o for o in options if o.kind != "attribut"]
    return guided_explanation(ToyLogitScorer(), context, options, budget, groups, donors,
                              lambda *a: [], variant, sufficiency)


def test_guided_search_respects_the_budget_and_stops_without_gain(context):
    # With fixed features, {t1} has J = 1, {t1, t2} has J = 3, and t3 adds nothing.
    assert toy_search(context, 1, "G-structure")[1] == ["transaction 1"]
    chosen, names, result, calls = toy_search(context, 5, "G-structure")
    assert chosen == Elements((1, 2)) and names == ["unité 1-2"]
    assert result["gain_fixed"] == pytest.approx(3.0) and calls > 0
    # In full mode, replace omitted time. Both the group and the feature are needed.
    chosen, names, result, _ = toy_search(context, 3, "G-complète")
    assert names == ["unité 1-2", "heure"] and result["gain"] == pytest.approx(6.0)
    # G* stops when the explanation alone preserves 90% of the score.
    assert toy_search(context, 20, "G-complète", sufficiency=0.9)[1] == ["unité 1-2", "heure"]
    singles, _ = best_singles(ToyLogitScorer(), context, 2, {"heure": np.array([0])},
                              np.zeros((1, 6)), lambda *a: [])
    assert singles == [1, 2]


def test_candidates_list_named_units_before_single_transactions():
    units = {"fan_out_u": [], "received_u": ["a", "b"], "fan_in_v": ["c"], "sent_v": [],
             "parallel": [], "cycles": [["a", "c"]], "chains": [], "new_relation": True,
             "new_sender": False, "new_receiver": True}
    local = {"a": 1, "b": 2, "c": 3}
    groups = {"heure": np.array([0]), "format": np.array([1])}
    structure = candidates(None, units, groups, local, [3], "G-structure")
    assert [c.name for c in structure] == ["virements reçus par u", "éventail entrant vers v",
                                           "cycle 1", "transaction 3"]
    complete = candidates(None, units, groups, local, [3], "G-complète")
    assert [c.name for c in complete if c.kind in ("attribut", "absence")] == [
        "heure", "format", "relation nouvelle", "destinataire sans passé"]


class AlternativeScorer:
    """Log-odds are 3 if t1 or t2 is present and 0 otherwise. In single mode, only t1 counts."""

    def __init__(self, single=False):
        self.single = single

    def score_worlds(self, context, worlds):
        logit = []
        for w in worlds:
            keep = np.ones(context.num_edges, bool) if w.keep is None else w.keep
            logit.append(3.0 * bool(keep[1] if self.single else keep[1] or keep[2]))
        logit = np.array(logit)
        return logit / 10, logit


def test_redundancy_flags_interchangeable_reasons(context):
    groups = {"heure": np.array([0])}
    donors = np.zeros((1, 6))
    options = [Candidate(f"transaction {i}", "transaction", Elements((i,))) for i in (1, 2, 3)]

    def check(scorer, budget):
        first = guided_explanation(scorer, context, options, budget, groups, donors,
                                   lambda *a: [], "G-structure")[0]
        return first, redundancy_check(scorer, context, options, budget, groups, donors, donors,
                                       lambda *a: [], first, 0.9)

    # At budget one, either t1 or t2 suffices. Each has J = 0 because the other
    # still accounts for the score, and each improves on J(∅) = −3 by 3.
    first, found = check(AlternativeScorer(), 1)
    assert first == Elements((1,)) and found["second"] == Elements((2,))
    assert found["empty_gain_fixed"] == pytest.approx(-3.0)
    assert found["redundancy_ratio"] == pytest.approx(1.0) and found["non_unique"]
    # Removing both at once makes the evidence necessary.
    assert found["union_fid_plus_logit"] == pytest.approx(3.0)
    # At budget two, the first explanation already includes both reasons.
    first, found = check(AlternativeScorer(), 2)
    assert first == Elements((1, 2)) and not found["non_unique"]
    # With only one reason, the second search finds no useful evidence.
    first, found = check(AlternativeScorer(single=True), 1)
    assert first == Elements((1,)) and found["second"].size == 0 and not found["non_unique"]
