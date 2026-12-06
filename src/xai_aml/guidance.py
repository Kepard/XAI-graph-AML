"""Learn an explanation selection rule from the local neighborhood (iteration 6c).

Two shallow decision trees use the 13 strict descriptors, context size,
and absence flags. They exclude target attributes, model scores, labels,
and ground truth. The first predicts whether removing all context
decreases the log-odds score with fixed features. The second chooses E1
or E2 by fixed-feature J at the given budget, favoring E1 in a tie.

Evaluate with repeated cross-validation and average each target's
out-of-fold predictions.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from xai_aml.descriptors import DESCRIPTORS

FLAGS = ["new_relation", "new_sender", "new_receiver"]
# Minimum log-odds drop to consider context incriminating. M2 uses batches,
# and repeat evaluations of one context can differ by up to 3e-6.
TOLERANCE = 1e-4
FEATURES = [*DESCRIPTORS, "n_candidates", *FLAGS]
# Exclude ground truth, model outputs, and target features from the selection rule.
FORBIDDEN = {"label", "cohort", "pattern", "mates_context", "mates_prior", "p_original",
             "logit_original", "logit_target_only", "incriminates", "best_structure",
             "threshold", "detected"}


def rule_features(descriptors, n_candidates):
    """Build selection rule features for targets indexed by tx_id."""
    table = descriptors.loc[n_candidates.index, DESCRIPTORS].copy()
    table["n_candidates"] = n_candidates
    table["new_relation"] = (table.parallel == 0).astype(int)
    table["new_sender"] = (table.src_in + table.src_out == 0).astype(int)
    table["new_receiver"] = (table.dst_in + table.dst_out == 0).astype(int)
    if FORBIDDEN & set(table.columns):
        raise AssertionError("The selection rule received an excluded feature.")
    return table[FEATURES]


def case_table(explanations, descriptors, budget, target_only=None):
    """Build one row per model and target with features, labels, J, and correctness.

    Optional target_only provides log-odds after removing context when
    these scores are stored separately.
    """
    k = explanations[explanations.budget == budget]
    keys = ["model", "tx_id"]
    base = k.drop_duplicates(keys).set_index(keys)[
        ["label", "cohort", "pattern", "n_candidates", "logit_original", "mates_context"]
        + (["logit_target_only"] if "logit_target_only" in k else [])]
    if target_only is not None:
        base["logit_target_only"] = target_only.reindex(base.index)
    if base.logit_target_only.isna().any():
        raise ValueError("A target is missing its score without context.")
    by_strategy = k.set_index([*keys, "strategy"])
    gains = by_strategy.gain_fixed.unstack()
    recall = by_strategy.recall.unstack()
    seconds = by_strategy.seconds.unstack()
    table = base.join(gains[["E1", "E2", "G-structure"]].add_prefix("J_"))
    table = table.join(recall[["E1", "E2", "G-structure"]].add_prefix("recall_"))
    table["seconds_G-structure"] = seconds["G-structure"]
    table["incriminates"] = (table.logit_original - table.logit_target_only
                             > TOLERANCE).astype(int)
    table["best_structure"] = np.where(table.J_E2 > table.J_E1, "E2", "E1")
    table.loc[table.J_E1.isna(), "best_structure"] = None
    table = table.reset_index()
    sizes = table.drop_duplicates("tx_id").set_index("tx_id").n_candidates
    features = rule_features(descriptors, sizes).drop(columns="n_candidates")
    return table.merge(features, left_on="tx_id", right_index=True, how="left",
                       validate="many_to_one").set_index(keys)


def tree(max_depth, min_samples_leaf, class_weight, seed):
    return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  class_weight=class_weight, random_state=seed)


def out_of_fold(features, labels, cfg, seed):
    """Return out-of-fold predictions, one column per cross-validation repetition."""
    features, labels = np.asarray(features, dtype=float), np.asarray(labels)
    predictions = np.empty((len(labels), cfg["repeats"]), dtype=labels.dtype)
    for repeat in range(cfg["repeats"]):
        folds = StratifiedKFold(cfg["folds"], shuffle=True, random_state=seed + repeat)
        for train, test in folds.split(features, labels):
            model = tree(cfg["max_depth"], cfg["min_samples_leaf"], cfg["class_weight"], seed)
            model.fit(features[train], labels[train])
            predictions[test, repeat] = model.predict(features[test])
    return predictions


def balanced_accuracy(labels, correct):
    """Calculate balanced accuracy from each target's mean correctness."""
    labels, correct = np.asarray(labels), np.asarray(correct, dtype=float)
    return float(np.mean([correct[labels == c].mean() for c in np.unique(labels)]))


def bootstrap_balanced(labels, correct, repeats, rng, level=0.95):
    """Bootstrap balanced accuracy across targets, stratified by class."""
    labels, correct = np.asarray(labels), np.asarray(correct, dtype=float)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    draws = [np.mean([correct[rng.choice(g, len(g))].mean() for g in groups])
             for _ in range(repeats)]
    tail = (1 - level) / 2
    return {"mean": balanced_accuracy(labels, correct), "low": float(np.quantile(draws, tail)),
            "high": float(np.quantile(draws, 1 - tail)), "n": len(labels)}


def chosen_values(predictions, values):
    """Average the selected strategy value over repeats for each target.

    values contains one row per target and one column per strategy.
    predictions provides the chosen column names.
    """
    columns = {name: i for i, name in enumerate(values.columns)}
    array = values.to_numpy(dtype=float)
    picked = np.vectorize(columns.get)(predictions)
    return np.take_along_axis(array, picked, axis=1).mean(axis=1)


def describe(model, names):
    return export_text(model, feature_names=list(names), show_weights=True)


def fit_rule(cases, label, cfg, seed):
    model = tree(cfg["max_depth"], cfg["min_samples_leaf"], cfg["class_weight"], seed)
    model.fit(cases[FEATURES].to_numpy(dtype=float), cases[label].to_numpy())
    return model


def learnable(labels, cfg):
    """Check class counts against the required fold and leaf sizes."""
    counts = pd.Series(labels).value_counts()
    return len(counts) == 2 and counts.min() >= cfg["folds"] * cfg["min_samples_leaf"] // 2
