"""Compute fidelity, size, shape, and stability of graph explanations.

For context G and evidence E excluding the target, Fid+ measures the
score drop when E is removed. Fid− measures the drop when only E and
the target are kept. These generalize the prototype's comprehensiveness
and sufficiency gap using the illicit class score. Report probability
and log-odds differences and compare with size-matched random evidence.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from xai_aml.scorers import World


def _candidates(context):
    target = int(context.target_pos)
    return [i for i in range(context.num_edges) if i != target]


def fidelity(scorer, context, selections, repeats, rng, extra_sizes=()):
    """Evaluate context selections and size-matched random controls.

    Return the original and target-only scores, metrics for each selection,
    and random draws and mean metrics for each selection size.
    """
    n, target = context.num_edges, int(context.target_pos)
    candidates = _candidates(context)
    masks = [np.ones(n, dtype=bool), np.eye(n, dtype=bool)[target]]

    def keep_remove(positions):
        keep = np.eye(n, dtype=bool)[target]
        keep[list(positions)] = True
        remove = np.ones(n, dtype=bool)
        remove[list(positions)] = False
        return [keep, remove]

    for positions in selections.values():
        if target in positions or len(set(positions)) != len(positions):
            raise ValueError("An explanation must exclude the target and duplicates.")
        masks += keep_remove(positions)
    sizes = sorted({len(p) for p in selections.values()} | set(extra_sizes))
    draws = {size: [rng.choice(candidates, size, replace=False).tolist()
                    for _ in range(repeats)] for size in sizes if 0 < size <= len(candidates)}
    for size in draws:
        for positions in draws[size]:
            masks += keep_remove(positions)
    p, logit = scorer.score(context, np.array(masks))
    reference = {"p_original": float(p[0]), "logit_original": float(logit[0]),
                 "p_empty": float(p[1]), "logit_empty": float(logit[1])}

    def gaps(keep, remove):
        return {"p_keep": float(p[keep]), "p_remove": float(p[remove]),
                "fid_plus": float(p[0] - p[remove]), "fid_minus": float(p[0] - p[keep]),
                "fid_plus_logit": float(logit[0] - logit[remove]),
                "fid_minus_logit": float(logit[0] - logit[keep])}

    metrics, row = {}, 2
    for name in selections:
        metrics[name] = gaps(row, row + 1)
        row += 2
    random = {}
    for size, positions in draws.items():
        rows = [gaps(row + 2 * i, row + 2 * i + 1) for i in range(len(positions))]
        random[size] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        random[size]["draws"] = positions
        row += 2 * len(positions)
    if 0 in sizes:  # The empty explanation is its own control.
        random[0] = {**gaps(1, 0), "draws": [[]]}
    return reference, metrics, random


def decision(p_original, p_keep, p_remove, threshold):
    """Record whether the alert drops without E and whether it survives with E alone."""
    detected = p_original >= threshold
    return {"detected": bool(detected),
            "alert_lost_on_removal": bool(detected and p_remove < threshold),
            "alert_kept_alone": bool(detected and p_keep >= threshold)}


def characterization(fid_plus, fid_minus):
    """Compute the GraphFramEx harmonic mean of Fid+ and 1 − Fid− clipped to [0, 1]."""
    necessity = min(max(fid_plus, 0.0), 1.0)
    sufficiency = 1.0 - min(max(fid_minus, 0.0), 1.0)
    total = necessity + sufficiency
    return 2 * necessity * sufficiency / total if total > 0 else 0.0


def shape(context, positions):
    """Describe connectivity, accounts, and recognizable structure of E plus the target.

    The stored shape keys are cycle, éventail (fan of at least three distinct
    counterparties), chaîne amont (an inbound transfer to the sender), and
    aucun (none), in order of precedence.
    """
    target = int(context.target_pos)
    u, v = context.edge_index[:, target].tolist()
    edges = [tuple(context.edge_index[:, i].tolist()) for i in positions]
    undirected = nx.Graph([(u, v), *edges])
    directed = nx.DiGraph(edges)
    if u != v and directed.has_node(v) and directed.has_node(u) and nx.has_path(directed, v, u):
        named = "cycle"
    elif (len({b for a, b in edges if a == u} | {v}) >= 3
          or len({a for a, b in edges if b == v} | {u}) >= 3):
        named = "éventail"
    elif any(b == u for _, b in edges):
        named = "chaîne amont"
    else:
        named = "aucun"
    return {"accounts": undirected.number_of_nodes(),
            "connected": nx.is_connected(undirected), "shape": named}


def perturbation(context, protected, fraction, rng):
    """Sample legitimate context positions except the target and protected items."""
    target = int(context.target_pos)
    licit = [i for i in range(context.num_edges)
             if i != target and i not in set(protected) and int(context.y[i]) == 0]
    if not licit:
        return None
    count = max(1, int(round(fraction * len(licit))))
    return sorted(rng.choice(licit, count, replace=False).tolist())


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def bootstrap_ci(values, repeats, rng, level=0.95):
    """Moyenne et intervalle de confiance par bootstrap (percentiles)."""
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (repeats, len(values)), replace=True).mean(1)
    tail = (1 - level) / 2
    return {"mean": float(values.mean()), "low": float(np.quantile(means, tail)),
            "high": float(np.quantile(means, 1 - tail)), "n": len(values)}


# Mixed explanations include transactions, feature groups, and absences (iteration 5).

@dataclass(frozen=True)
class Elements:
    """Explanation items include context transaction positions, target feature groups,
    and absences. The budget counts all three kinds.
    """
    transactions: tuple = ()
    attributes: tuple = ()
    absences: tuple = ()

    @property
    def size(self):
        return len(self.transactions) + len(self.attributes) + len(self.absences)

    def union(self, other):
        def merge(a, b):
            return tuple(sorted(set(a) | set(b)))
        return Elements(merge(self.transactions, other.transactions),
                        merge(self.attributes, other.attributes),
                        merge(self.absences, other.absences))


def _replaced(row, donor, groups, names):
    out = np.array(row, dtype=np.float64, copy=True)
    for name in names:
        out[groups[name]] = donor[groups[name]]
    return out


def explanation_worlds(context, elements, groups, donors, contradict, complete=True):
    """Construct the perturbed inputs needed to evaluate fidelity.

    undo removes selected transactions, replaces selected features with
    donor values, and contradicts cited absences. keep_fixed retains selected
    transactions plus the target with original features. keep also replaces
    uncited groups in full mode. Without randomized items (features or
    absences), undo needs only one input.
    """
    target = int(context.target_pos)
    row = context.edge_attr[target].numpy()
    remove = np.ones(context.num_edges, dtype=bool)
    remove[list(elements.transactions)] = False
    only = np.eye(context.num_edges, dtype=bool)[target]
    only[list(elements.transactions)] = True
    worlds, roles = [], []
    if elements.attributes or elements.absences:
        for i, donor in enumerate(donors):
            attributes = (_replaced(row, donor, groups, elements.attributes)
                          if elements.attributes else None)
            added = contradict(elements.absences, donor, i) if elements.absences else ()
            worlds.append(World(keep=remove, attributes=attributes, added=tuple(added)))
            roles.append("undo")
    else:
        worlds.append(World(keep=remove))
        roles.append("undo")
    worlds.append(World(keep=only))
    roles.append("keep_fixed")
    if complete:
        others = [g for g in groups if g not in elements.attributes]
        if others:
            for donor in donors:
                worlds.append(World(keep=only, attributes=_replaced(row, donor, groups, others)))
                roles.append("keep")
        else:
            worlds.append(World(keep=only))
            roles.append("keep")
    return worlds, roles


def evaluate_explanations(scorer, context, explanations, groups, donors, contradict,
                          complete=True):
    """Batch the fidelity evaluations for several explanations in one model call.

    Fid+ undoes the evidence. Fixed-feature or full Fid− keeps the evidence.
    J = Fid+ − Fid− combines necessity and sufficiency in log-odds.
    """
    worlds, owners, roles = [World()], [None], ["original"]
    for j, elements in enumerate(explanations):
        w, r = explanation_worlds(context, elements, groups, donors, contradict, complete)
        worlds += w
        roles += r
        owners += [j] * len(w)
    p, logit = scorer.score_worlds(context, worlds)
    owners, roles = np.array(owners, dtype=object), np.array(roles)
    p0, l0 = float(p[0]), float(logit[0])
    results = []
    for j in range(len(explanations)):
        def mean(values, role):
            return float(values[(owners == j) & (roles == role)].mean())
        r = {"p_original": p0, "logit_original": l0,
             "p_undo": mean(p, "undo"), "logit_undo": mean(logit, "undo"),
             "p_keep_fixed": mean(p, "keep_fixed"), "logit_keep_fixed": mean(logit, "keep_fixed")}
        r["fid_plus"], r["fid_plus_logit"] = p0 - r["p_undo"], l0 - r["logit_undo"]
        r["fid_minus_fixed"] = p0 - r["p_keep_fixed"]
        r["fid_minus_fixed_logit"] = l0 - r["logit_keep_fixed"]
        r["gain_fixed"] = r["fid_plus_logit"] - r["fid_minus_fixed_logit"]
        if complete:
            r["p_keep"], r["logit_keep"] = mean(p, "keep"), mean(logit, "keep")
            r["fid_minus"], r["fid_minus_logit"] = p0 - r["p_keep"], l0 - r["logit_keep"]
            r["gain"] = r["fid_plus_logit"] - r["fid_minus_logit"]
        r["worlds"] = int((owners == j).sum())
        results.append(r)
    return results


def composite_fidelity(scorer, context, elements, groups, donors, contradict, absences,
                       repeats, rng):
    """Compare an explanation with random evidence of the same composition.

    Each random draw matches counts of context transactions, feature groups,
    and absences that hold for the target.
    """
    candidates = _candidates(context)
    draws = []
    for _ in range(repeats):
        draws.append(Elements(
            tuple(sorted(rng.choice(candidates, len(elements.transactions), replace=False)
                         .tolist())) if elements.transactions else (),
            tuple(sorted(rng.choice(list(groups), len(elements.attributes), replace=False)
                         .tolist())) if elements.attributes else (),
            tuple(sorted(rng.choice(list(absences), len(elements.absences), replace=False)
                         .tolist())) if elements.absences else ()))
    results = evaluate_explanations(scorer, context, [elements, *draws], groups, donors,
                                    contradict)
    out = dict(results[0])
    for key in ("fid_plus", "fid_plus_logit", "fid_minus", "fid_minus_logit", "fid_minus_fixed",
                "fid_minus_fixed_logit", "gain", "gain_fixed"):
        out[f"random_{key}"] = float(np.mean([r[key] for r in results[1:]]))
    return out


# Robust fidelity follows Zheng et al., "Towards Robust Fidelity for Evaluating
# Explainability of GNNs" (ICLR 2024), extended to mixed explanations.

ROBUST_KEYS = ("fid_plus", "fid_plus_logit", "fid_minus_fixed", "fid_minus_fixed_logit",
               "fid_minus", "fid_minus_logit", "gain_fixed", "gain")


def _robust_sample(context, row, elements, others, uncited, groups, donor, index, contradict,
                   alpha_plus, alpha_minus, rng):
    """Build undo, fixed-feature keep, and full keep inputs for one robust draw."""
    removed = [i for i in elements.transactions if rng.random() < alpha_plus]
    replaced = [g for g in elements.attributes if rng.random() < alpha_plus]
    contradicted = [a for a in elements.absences if rng.random() < alpha_plus]
    keep = np.ones(context.num_edges, dtype=bool)
    keep[removed] = False
    undo = World(keep=keep,
                 attributes=_replaced(row, donor, groups, replaced) if replaced else None,
                 added=tuple(contradict(contradicted, donor, index)) if contradicted else ())
    kept = np.ones(context.num_edges, dtype=bool)
    kept[[i for i in others if rng.random() >= alpha_minus]] = False
    swapped = [g for g in uncited if rng.random() >= alpha_minus]
    keep_complete = World(keep=kept,
                          attributes=_replaced(row, donor, groups, swapped) if swapped else None)
    return [undo, World(keep=kept), keep_complete]


def robust_fidelity(scorer, context, elements, groups, donors, contradict, absences,
                    alpha_plus, alpha_minus, samples, rng):
    """Evaluate robust fidelity and its composition-matched random baseline.

    Undo each evidence item with probability alpha_plus. For sufficiency,
    keep each uncited transaction with probability alpha_minus and, in full
    mode, replace each uncited feature group with probability 1 − alpha_minus.

    Cycle through evaluation donors. With alpha_plus = 1 and alpha_minus = 0,
    recover classical fidelity. Each baseline draw matches the same evidence
    composition and perturbation procedure.
    """
    target = int(context.target_pos)
    row = context.edge_attr[target].numpy()
    candidates = _candidates(context)
    names = list(groups)

    def sample(e, m):
        chosen = set(e.transactions)
        return _robust_sample(context, row, e, [i for i in candidates if i not in chosen],
                              [g for g in names if g not in e.attributes], groups,
                              donors[m % len(donors)], m, contradict, alpha_plus, alpha_minus,
                              rng)

    worlds = [World()]
    for m in range(samples):
        worlds += sample(elements, m)
    for m in range(samples):
        draw = Elements(
            tuple(sorted(rng.choice(candidates, len(elements.transactions), replace=False)
                         .tolist())) if elements.transactions else (),
            tuple(sorted(rng.choice(names, len(elements.attributes), replace=False).tolist()))
            if elements.attributes else (),
            tuple(sorted(rng.choice(list(absences), len(elements.absences), replace=False)
                         .tolist())) if elements.absences else ())
        worlds += sample(draw, m)
    p, logit = scorer.score_worlds(context, worlds)
    p0, l0 = float(p[0]), float(logit[0])

    def measures(offset):
        part = slice(offset, offset + 3 * samples)
        pu, pf, pk, lu, lf, lk = (np.asarray(v[part])[i::3] for v in (p, logit) for i in range(3))
        out = {"fid_plus": p0 - pu.mean(), "fid_plus_logit": l0 - lu.mean(),
               "fid_minus_fixed": p0 - pf.mean(), "fid_minus_fixed_logit": l0 - lf.mean(),
               "fid_minus": p0 - pk.mean(), "fid_minus_logit": l0 - lk.mean()}
        out["gain_fixed"] = out["fid_plus_logit"] - out["fid_minus_fixed_logit"]
        out["gain"] = out["fid_plus_logit"] - out["fid_minus_logit"]
        return {key: float(value) for key, value in out.items()}

    explanation, witness = measures(1), measures(1 + 3 * samples)
    return {"p_original": p0, "logit_original": l0, **explanation,
            **{f"random_{key}": value for key, value in witness.items()},
            "worlds": len(worlds)}
