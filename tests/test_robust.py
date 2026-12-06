import numpy as np
import pytest

from xai_aml.explanation_quality import (ROBUST_KEYS, Elements, evaluate_explanations,
                                         robust_fidelity)
from xai_aml.scorers import Added

GROUPS = {"heure": np.array([0]), "reste": np.array([1, 2, 3, 4, 5])}
DONORS = np.full((2, 6), 9.0)


class AdditiveScorer:
    """Record the evaluated worlds for checking the composition of the random control."""

    def __init__(self):
        self.worlds = []

    def score_worlds(self, context, worlds):
        self.worlds = list(worlds)
        original = context.edge_attr[int(context.target_pos)].numpy()
        logit = []
        for w in worlds:
            keep = np.ones(context.num_edges, bool) if w.keep is None else w.keep
            attributes = original if w.attributes is None else w.attributes
            logit.append(2.0 * keep[1] + keep[2] + 3.0 * (attributes[0] == original[0])
                         - 2.0 * bool(w.added))
        logit = np.array(logit)
        return logit / 10, logit


def contradict(absences, donor, index):
    return [Added(0, -1, 0, tuple(donor)) for _ in absences]


def robust(context, elements, alpha_plus, alpha_minus, samples, seed=0, scorer=None):
    return robust_fidelity(scorer or AdditiveScorer(), context, elements, GROUPS, DONORS,
                           contradict, ["relation nouvelle"], alpha_plus, alpha_minus, samples,
                           np.random.default_rng(seed))


EXPLANATIONS = [Elements((1, 2)), Elements((1,), ("heure",)),
                Elements((), (), ("relation nouvelle",)), Elements((3,), ("reste",))]


def test_classical_fidelity_is_the_limit_case(context):
    for elements in EXPLANATIONS:
        expected = evaluate_explanations(AdditiveScorer(), context, [elements], GROUPS, DONORS,
                                         contradict)[0]
        got = robust(context, elements, 1.0, 0.0, len(DONORS))
        for key in ROBUST_KEYS:
            assert got[key] == pytest.approx(expected[key]), (elements, key)


def test_no_perturbation_means_no_fidelity_gap(context):
    for elements in EXPLANATIONS:
        got = robust(context, elements, 0.0, 1.0, 20)
        for key in ROBUST_KEYS:
            if not key.startswith("gain"):
                assert got[key] == pytest.approx(0.0), (elements, key)


def test_expectation_matches_hand_computation(context):
    # For Fid+, remove t1 (2) and t2 (1) with probability 0.5 each, averaging 1.5.
    # For Fid−, removing t3 and t4 has no effect, giving 0 with fixed features.
    # Replacing uncited time with probability 0.5 gives 1.5 in full mode.
    got = robust(context, Elements((1, 2)), 0.5, 0.5, 4000)
    assert got["fid_plus_logit"] == pytest.approx(1.5, abs=0.1)
    assert got["fid_minus_fixed_logit"] == pytest.approx(0.0, abs=1e-12)
    assert got["fid_minus_logit"] == pytest.approx(1.5, abs=0.1)
    assert got["gain"] == pytest.approx(0.0, abs=0.15)


def test_witness_has_the_same_composition(context):
    scorer = AdditiveScorer()
    samples = 30
    got = robust(context, Elements((1, 2), ("heure",)), 1.0, 0.0, samples, scorer=scorer)
    assert got["worlds"] == 1 + 6 * samples
    witness_undo = scorer.worlds[1 + 3 * samples::3]
    assert len(witness_undo) == samples
    for world in witness_undo:
        assert (~world.keep).sum() == 2 and world.keep[0]
        assert world.attributes is not None and not world.added
