"""Metrics for ranking transactions and evaluating explanations."""

import numpy as np
import networkx as nx
import torch
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)

# Local patterns form a star around one account. Other patterns span multiple hops.
LOCAL_PATTERNS = ("FAN-IN", "FAN-OUT")


def prediction_metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if len(labels) == 0:
        raise ValueError("No examples to evaluate.")
    predicted = probabilities >= 0.5
    return {
        "n": len(labels), "positive": int(labels.sum()),
        "prevalence": float(labels.mean()),
        "average_precision": float(average_precision_score(labels, probabilities))
        if len(np.unique(labels)) == 2 else None,
        "precision_at_0.5": float(precision_score(labels, predicted, zero_division=0)),
        "recall_at_0.5": float(recall_score(labels, predicted, zero_division=0)),
        "f1_at_0.5": float(f1_score(labels, predicted, zero_division=0)),
    }


def choose_threshold(labels, scores):
    """Choose the decision threshold that maximizes illicit-class F1 on validation."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0)
    # The final curve point has zero recall and no threshold.
    # Break F1 ties with the higher threshold to produce fewer alerts.
    f1 = f1[:-1]
    return float(thresholds[len(f1) - 1 - int(np.argmax(f1[::-1]))])


def classification_at(labels, scores, threshold):
    labels, predicted = np.asarray(labels), np.asarray(scores) >= threshold
    return {
        "threshold": float(threshold), "alerts": int(predicted.sum()),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
    }


def recall_at_precision(labels, scores, level):
    """Return the best recall at precision of at least level, or zero if none qualify."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    reachable = recall[precision >= level]
    return float(reachable.max()) if len(reachable) else 0.0


def pattern_breakdown(labels, scores, threshold, pattern_types):
    """Report threshold recall and AP by pattern type and group.

    Each positive has a pattern type or None if outside all patterns. For a
    group's AP, compare its positives against every negative.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    types = np.array([t if t is not None else "hors motif" for t in pattern_types], dtype=object)
    positive, negative = labels == 1, labels == 0
    groups = {"tous": positive, "locaux": positive & np.isin(types, LOCAL_PATTERNS),
              "longs": positive & ~np.isin(types, [*LOCAL_PATTERNS, "hors motif"]),
              "hors motif": positive & (types == "hors motif")}
    for name in sorted(set(types[positive]) - {"hors motif"}):
        groups[name] = positive & (types == name)
    out = {}
    for name, members in groups.items():
        if not members.any():
            continue
        keep = members | negative
        out[name] = {
            "positive": int(members.sum()),
            "recall": float((scores[members] >= threshold).mean()),
            "average_precision": float(average_precision_score(labels[keep], scores[keep])),
        }
    return out


def explanation_metrics(p_original, p_keep, p_remove, p_empty, original_class):
    # Measure all differences on the original predicted class, including legitimate cases.
    def class_score(p):
        return p if original_class == 1 else 1 - p
    original, keep, remove = map(class_score, (p_original, p_keep, p_remove))
    return {
        "p_illicit_original": p_original, "p_illicit_keep": p_keep,
        "p_illicit_remove": p_remove, "p_illicit_target_only": p_empty,
        "sufficiency_gap": original - keep,
        "comprehensiveness": original - remove,
        "class_preserved": bool((p_keep >= 0.5) == bool(original_class)),
    }


def evaluate_context(model, context, selected, random_repeats=10, seed=42):
    """Evaluate message masks with fixed target attributes and ports."""
    target = int(context.target_pos)
    selected = list(selected)
    if target in selected or len(set(selected)) != len(selected):
        raise ValueError("The selected context must exclude the target and duplicates.")
    device = context.edge_attr.device

    def probability(mask=None):
        with torch.no_grad():
            return float(model(context, mask)[target].softmax(-1)[1])

    def masks(indices):
        keep = torch.zeros(context.num_edges, device=device)
        keep[target] = 1
        keep[indices] = 1
        remove = torch.ones(context.num_edges, device=device)
        remove[indices] = 0
        return keep, remove

    original = probability()
    all_one = probability(torch.ones(context.num_edges, device=device))
    if abs(original - all_one) > 1e-6:
        raise AssertionError("The identity mask changed the prediction.")
    keep, remove = masks(selected)
    empty, _ = masks([])
    result = explanation_metrics(original, probability(keep), probability(remove),
                                 probability(empty), int(original >= 0.5))
    result["identity_error"] = abs(original - all_one)
    result["selected_context_edges"] = len(selected)
    result["available_context_edges"] = context.num_edges - 1
    graph = nx.Graph()
    for i in [target] + selected:
        graph.add_edge(*context.edge_index[:, i].cpu().tolist())
    result["connected_to_target_ignoring_direction"] = nx.is_connected(graph)
    candidates = np.array([i for i in range(context.num_edges) if i != target])
    rng = np.random.default_rng(seed)
    random_scores = []
    for _ in range(random_repeats):
        sampled = rng.choice(candidates, len(selected), replace=False).tolist()
        random_keep, random_remove = masks(sampled)
        random_scores.append(explanation_metrics(
            original, probability(random_keep), probability(random_remove),
            result["p_illicit_target_only"], int(original >= 0.5),
        ))
    for key in ("sufficiency_gap", "comprehensiveness"):
        result[f"random_{key}_mean"] = float(np.mean([r[key] for r in random_scores]))
    return result
