"""Build explanations by greedily selecting named evidence items.

Candidates include named groups, cycles, upstream chains, and strong
individual transactions. G-structure uses fixed-feature Fid− and
compares search against E1–E3. G-full (stored as G-complète) adds
features and absences and replaces omitted features for full Fid−.

Add the item with the largest increase in J = Fid+ − Fid− that fits
the budget. Stop when budget is exhausted or no candidate improves J.
For G*, also stop when retained evidence preserves the requested
fraction of the initial score.

Test redundancy by rerunning the search on candidates disjoint from
the first explanation.
"""

from dataclasses import dataclass

from xai_aml.explanation_quality import Elements, evaluate_explanations
from xai_aml.explainers.units import ABSENCES, GROUP_UNITS

VARIANTS = {"G-structure": {"gain": "gain_fixed", "complete": False},
            "G-complète": {"gain": "gain", "complete": True}}


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    elements: Elements


def candidates(context, units, groups, local, singles, variant):
    """Build a target's candidates from nonempty named groups and individual transactions."""
    out = []
    for key, name in GROUP_UNITS.items():
        if units[key]:
            out.append(Candidate(name, "unité", Elements(tuple(sorted(local[t]
                                                                      for t in units[key])))))
    for kind, key in (("cycle", "cycles"), ("chaîne amont", "chains")):
        for i, path in enumerate(units[key]):
            out.append(Candidate(f"{kind} {i + 1}", "chemin",
                                 Elements(tuple(sorted({local[t] for t in path})))))
    if VARIANTS[variant]["complete"]:
        out += [Candidate(group, "attribut", Elements(attributes=(group,))) for group in groups]
        out += [Candidate(name, "absence", Elements(absences=(name,)))
                for key, name in ABSENCES.items() if units[key]]
    out += [Candidate(f"transaction {position}", "transaction", Elements((position,)))
            for position in singles]
    return out


def best_singles(scorer, context, count, groups, donors, contradict):
    """Rank individual context transactions by fixed-feature J."""
    target = int(context.target_pos)
    positions = [i for i in range(context.num_edges) if i != target]
    if not positions:
        return [], 0
    results = evaluate_explanations(scorer, context, [Elements((i,)) for i in positions],
                                    groups, donors, contradict, complete=False)
    order = sorted(range(len(positions)), key=lambda j: (-results[j]["gain_fixed"], j))
    return [positions[j] for j in order[:count]], sum(r["worlds"] for r in results)


def guided_explanation(scorer, context, options, budget, groups, donors, contradict, variant,
                       sufficiency=None, tolerance=1e-9):
    """Run greedy search and return evidence, item names, metrics, and model evaluation count."""
    gain, complete = VARIANTS[variant]["gain"], VARIANTS[variant]["complete"]

    def evaluate(explanations):
        return evaluate_explanations(scorer, context, explanations, groups, donors,
                                     contradict, complete)

    chosen, names = Elements(), []
    current = evaluate([chosen])[0]
    calls = current["worlds"] + 1
    while True:
        moves = []
        for candidate in options:
            new = chosen.union(candidate.elements)
            if candidate.name not in names and chosen.size < new.size <= budget:
                moves.append((candidate, new))
        if not moves:
            break
        results = evaluate([new for _, new in moves])
        calls += sum(r["worlds"] for r in results) + 1
        best = max(range(len(moves)), key=lambda i: (results[i][gain], -i))
        if results[best][gain] <= current[gain] + tolerance:
            break
        chosen, current = moves[best][1], results[best]
        names.append(moves[best][0].name)
        if sufficiency is not None and current["p_keep"] >= sufficiency * current["p_original"]:
            break
    return chosen, names, current, calls


def second_explanation(scorer, context, options, budget, groups, donors, contradict, variant,
                       first, sufficiency=None):
    """Repeat the search using candidates disjoint from the initial explanation."""
    def disjoint(candidate):
        e = candidate.elements
        return not (set(e.transactions) & set(first.transactions)
                    or set(e.attributes) & set(first.attributes)
                    or set(e.absences) & set(first.absences))
    return guided_explanation(scorer, context, [c for c in options if disjoint(c)], budget,
                              groups, donors, contradict, variant, sufficiency)


def redundancy_check(scorer, context, options, budget, groups, search, evaluation, contradict,
                     first, threshold):
    """Search for a disjoint explanation and score it on held-out donors with fixed features.

    Compare the improvement Δ = J(E) − J(∅). Interchangeable explanations can
    both have J near zero and still improve substantially over an empty
    explanation. Flag the first as non-unique if Δ(E₁) > 0 and the second
    achieves at least the threshold fraction of Δ(E₁).
    """
    second, _, _, calls = second_explanation(scorer, context, options, budget, groups, search,
                                             contradict, "G-structure", first)
    results = evaluate_explanations(scorer, context, [Elements(), first, second,
                                                      first.union(second)],
                                    groups, evaluation, contradict, complete=False)
    empty, g1, g2 = (r["gain_fixed"] for r in results[:3])
    d1, d2 = g1 - empty, g2 - empty
    return {"second": second, "empty_gain_fixed": empty, "second_gain_fixed": g2,
            "second_fid_plus_logit": results[2]["fid_plus_logit"],
            "union_fid_plus_logit": results[3]["fid_plus_logit"],
            "redundancy_ratio": d2 / d1 if d1 > 0 else float("nan"),
            "non_unique": bool(d1 > 0 and second.size > 0 and d2 >= threshold * d1),
            "redundancy_calls": calls + sum(r["worlds"] for r in results) + 1}
