import pytest

from xai_aml.evaluation import (choose_threshold, classification_at, pattern_breakdown,
                                recall_at_precision)

# Hand calculation at threshold 0.6 gives precision 3/4 and recall 1 (best F1 = 6/7).
LABELS = [1, 1, 0, 1, 0, 0]
SCORES = [0.9, 0.8, 0.7, 0.6, 0.2, 0.1]


def test_threshold_maximizes_f1():
    assert choose_threshold(LABELS, SCORES) == 0.6
    assert classification_at(LABELS, SCORES, 0.6) == pytest.approx(
        {"threshold": 0.6, "alerts": 4, "precision": 0.75, "recall": 1.0, "f1": 6 / 7})
    # Break F1 ties with the higher threshold, which produces fewer alerts.
    assert choose_threshold([1, 0, 1, 0, 0, 1], [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]) == 0.7


def test_recall_at_fixed_precision():
    assert recall_at_precision(LABELS, SCORES, 0.9) == pytest.approx(2 / 3)
    assert recall_at_precision(LABELS, SCORES, 0.7) == 1.0
    assert recall_at_precision(LABELS, SCORES, 1.01) == 0.0


def test_pattern_breakdown_by_type_and_group():
    types = ["FAN-IN", "CYCLE", None, None, None, None]
    out = pattern_breakdown(LABELS, SCORES, 0.85, types)
    assert out["tous"] == pytest.approx({"positive": 3, "recall": 1 / 3,
                                         "average_precision": 11 / 12})
    assert out["locaux"] == {"positive": 1, "recall": 1.0, "average_precision": 1.0}
    assert out["longs"]["recall"] == 0.0 and out["CYCLE"]["positive"] == 1
    # A positive outside a pattern (0.6) ranks below a negative (0.7), giving AP = 1/2.
    assert out["hors motif"] == {"positive": 1, "recall": 0.0, "average_precision": 0.5}
