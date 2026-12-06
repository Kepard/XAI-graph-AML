import numpy as np
import pandas as pd

from xai_aml.descriptors import DESCRIPTORS
from xai_aml.guidance import (FEATURES, FORBIDDEN, case_table, chosen_values, fit_rule,
                              learnable, out_of_fold, rule_features)

CFG = {"max_depth": 3, "min_samples_leaf": 2, "class_weight": "balanced", "folds": 2,
       "repeats": 3}


def descriptors(ids):
    table = pd.DataFrame(0, index=pd.Index(ids, name="tx_id"), columns=DESCRIPTORS)
    table.loc[ids[0], ["src_in", "parallel"]] = [2, 1]
    return table


def test_rule_sees_only_prediction_time_variables():
    table = rule_features(descriptors(["a", "b"]), pd.Series([3, 0], index=["a", "b"]))
    assert list(table.columns) == FEATURES and not FORBIDDEN & set(table.columns)
    assert table.loc["a", ["new_relation", "new_sender"]].tolist() == [0, 0]
    assert table.loc["b", ["new_relation", "new_sender", "new_receiver"]].tolist() == [1, 1, 1]


def test_labels_of_both_questions():
    rows = []
    # a has incriminating context and E2 wins. b ties, so E1 wins.
    # b's score difference is within tolerance. c has no E1 or E2 candidates.
    for tx, logit, alone, gains in (("a", 2.0, 1.0, {"E1": 0.5, "E2": 0.9}),
                                    ("b", 2.0, 2.0 - 1e-6, {"E1": 0.3, "E2": 0.3}),
                                    ("c", 1.0, 1.0, {})):
        for strategy, gain in {**gains, "G-structure": 1.0}.items():
            rows.append({"model": "M1", "tx_id": tx, "budget": 5, "strategy": strategy,
                         "gain_fixed": gain, "recall": np.nan, "seconds": 0.01, "label": 1,
                         "cohort": "blanchiment", "pattern": None,
                         "n_candidates": 0 if tx == "c" else 3, "logit_original": logit,
                         "logit_target_only": alone, "mates_context": 0})
    table = case_table(pd.DataFrame(rows), descriptors(["a", "b", "c"]), 5).loc["M1"]
    assert table.incriminates.tolist() == [1, 0, 0]
    assert table.best_structure.tolist()[:2] == ["E2", "E1"] and table.best_structure["c"] is None
    assert table.loc["a", "src_in"] == 2


def test_tree_is_shallow_and_choices_are_read_back():
    rng = np.random.default_rng(0)
    features = pd.DataFrame(rng.normal(size=(40, len(FEATURES))), columns=FEATURES)
    labels = np.where(features[FEATURES[0]] > 0, "E2", "E1")
    cases = features.assign(best=labels)
    assert learnable(labels, CFG)
    model = fit_rule(cases, "best", {**CFG, "min_samples_leaf": 1}, 0)
    assert model.get_depth() <= 3
    predictions = out_of_fold(features, labels, CFG, 0)
    assert predictions.shape == (40, 3) and set(np.unique(predictions)) <= {"E1", "E2"}
    values = pd.DataFrame({"E1": [1.0, 2.0], "E2": [10.0, 20.0]})
    picked = chosen_values(np.array([["E1", "E2"], ["E2", "E2"]]), values)
    assert picked.tolist() == [5.5, 20.0]
    assert not learnable(np.array(["E1"] * 10 + ["E2"]), CFG)
