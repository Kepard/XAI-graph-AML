"""Explain a target with its transaction attributes (E5).

The five groups are time, amount, ports, currency, and format. Replace
one group with feature values from sampled training transactions, then
average the scores. Donors provide observed values with the context kept
intact. Select the group with the largest log-odds drop.
"""

import numpy as np

GROUPS = ("heure", "montant", "ports", "devise", "format")


def _group(name):
    if name == "timestamp_hours":
        return "heure"
    if name == "log_amount_received":
        return "montant"
    if name in ("log_in_port", "log_out_port"):
        return "ports"
    if name.startswith("receiving_currency="):
        return "devise"
    if name.startswith("payment_format="):
        return "format"
    raise ValueError(f"Feature {name} has no group.")


def attribute_groups(feature_names):
    """Return the mutually exclusive feature columns for each group."""
    groups = {group: [] for group in GROUPS}
    for i, name in enumerate(feature_names):
        groups[_group(name)].append(i)
    return {group: np.array(columns) for group, columns in groups.items()}


def donor_rows(attributes, draws, rng):
    """Sample encoded training transaction rows without replacement."""
    attributes = np.asarray(attributes)
    return attributes[np.sort(rng.choice(len(attributes), draws, replace=False))]


def replace_columns(row, donors, columns):
    """Copy row for each donor and substitute the selected donor columns."""
    rows = np.repeat(np.asarray(row)[None], len(donors), axis=0)
    rows[:, columns] = np.asarray(donors)[:, columns]
    return rows


def rank_groups(scorer, context, groups, donors, logit_original):
    """Return mean scores after replacing each group and rank groups by score drop."""
    row = context.edge_attr[int(context.target_pos)].numpy()
    blocks = [replace_columns(row, donors, columns) for columns in groups.values()]
    p, logit = scorer.score_attributes(context, np.concatenate(blocks))
    p, logit = p.reshape(len(groups), -1).mean(1), logit.reshape(len(groups), -1).mean(1)
    removed = {group: {"p": float(p[i]), "logit": float(logit[i])}
               for i, group in enumerate(groups)}
    # The stable sort breaks ties by GROUPS order.
    order = sorted(groups, key=lambda g: -(logit_original - removed[g]["logit"]))
    return order, removed


def keep_only(scorer, context, groups, donors, kept):
    """Average scores with only the kept groups, replacing all groups when kept is empty."""
    row = context.edge_attr[int(context.target_pos)].numpy()
    columns = np.concatenate([c for g, c in groups.items() if g not in kept])
    p, logit = scorer.score_attributes(context, replace_columns(row, donors, columns))
    return {"p": float(p.mean()), "logit": float(logit.mean())}
