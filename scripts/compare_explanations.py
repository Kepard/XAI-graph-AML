"""Compare two explainer seeds on the same targets with the detector fixed."""

import json

import numpy as np

from xai_aml.common import ROOT, load_config, write_json


def main():
    out = ROOT / load_config()["output"]
    a = json.loads((out / "pg_seed42/explanations.json").read_text())
    b = json.loads((out / "pg_seed43/explanations.json").read_text())
    left = {r["target_tx_id"]: r for r in a["records"] if r["split"] == "test"}
    right = {r["target_tx_id"]: r for r in b["records"] if r["split"] == "test"}
    if left.keys() != right.keys():
        raise ValueError("The two experiments use different transactions.")
    comparisons = []
    for key in left:
        x, y = left[key], right[key]
        if x["model_fingerprint"] != y["model_fingerprint"]:
            raise ValueError("The detector changed between experiments.")
        s, t = set(x["selected_tx_ids"]), set(y["selected_tx_ids"])
        comparisons.append({
            "target_tx_id": key, "jaccard": len(s & t) / len(s | t) if s | t else 1.,
            "nontrivial_selection": x["metrics"]["available_context_edges"] > len(s),
            "absolute_sufficiency_gap_difference": abs(
                x["metrics"]["sufficiency_gap"] - y["metrics"]["sufficiency_gap"]),
        })
    nontrivial = [r for r in comparisons if r["nontrivial_selection"]]
    report = {
        "seeds": [42, 43], "cases": comparisons,
        "mean_jaccard": float(np.mean([r["jaccard"] for r in comparisons])),
        "mean_jaccard_nontrivial": float(np.mean([r["jaccard"] for r in nontrivial]))
        if nontrivial else None,
        "nontrivial_cases": len(nontrivial),
        "scope": "Two explainer seeds on the selected inspection cohort",
    }
    write_json(out / "stability.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
