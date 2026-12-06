# Study design

## Dataset and time windows

IBM's AMLworld HI-Small contains 5,078,345 synthetic bank transactions and
515,088 accounts over about ten days in September 2022. `HI-Small_Patterns.txt`
records 370 laundering attempts across eight patterns (FAN-OUT, FAN-IN, CYCLE,
SCATTER-GATHER, GATHER-SCATTER, STACK, BIPARTITE, and RANDOM). These records
provide the ground truth for evaluating correctness. In the full dataset, 38%
of illicit transactions have no recorded pattern.

| Study period | Weekend (main) | Weekdays (structure study) |
| --- | ---: | ---: |
| Dates | September 3–5 | September 5–7 |
| Transactions | 414,812 | 964,739 |
| Accounts | 162,388 | 234,947 |
| Positives (train / validation / test) | 457 / 188 / 153 | 548 / 245 / 209 |

The 60/20/20 train/validation/test split follows chronological order. The main
prediction cohort contains 143 eligible laundering transactions after the
context-size cutoff.

## Neo4j property graph

```text
(:Account)-[:HELD_AT]->(:Bank)
(:Account)-[:SENT]->(:Transaction)-[:TO]->(:Account)
(:Transaction)-[:IN_PATTERN {line}]->(:Pattern)
(:Explanation)-[:EXPLAINS]->(:Transaction)
(:Explanation)-[:INCLUDES {rank, score}]->(:Transaction)
```

A transaction is a node so it can carry a label and be referenced by both
patterns and explanations. Neo4j relationships can connect nodes only.
`IN_PATTERN` represents ground truth reserved for evaluation. `EXPLAINS`
identifies the target, and `INCLUDES` links the transactions selected as
evidence. The `CORRECTNESS_QUERY` Cypher query measures overlap with the actual
pattern.

Study periods share one database and are distinguished by `dataset_id`. Every
node type has a uniqueness constraint on `(dataset_id, id)`. Transactions
are indexed on `(dataset_id, timestamp)` and `(dataset_id, split)`. See the
[schema and correctness query](../src/xai_aml/neo4j_store.py).

## Temporal protocol

`data.temporal` controls what the model can know when scoring a transaction.
A transaction's context is its two-hop neighborhood in both directions.
The experiment excludes and counts contexts larger than 1,000 transactions.

- **`strict`** is used in the final study. The context includes transactions
  from strictly earlier minutes. IBM timestamps have minute-level resolution
  and the CSV order is unreliable, so the target minute is excluded. IBM
  ports are recalculated under the same rule.
- **`retrospective`** is the default used by the prototype and window selection
  study. It uses the entire visible graph of the partition, including later
  transactions. This introduces temporal leakage.

Prepared data records its protocol. `train.py` and `explain.py` reject a
configuration with a different protocol.

## Prediction models

| Model | Method |
| --- | --- |
| M0 | Counts five Cypher rules that hold for the target (fan-out, fan-in, new relationship, upstream chain, cycle) |
| M1 | `HistGradientBoostingClassifier` on 40 features (25 transaction attributes, two ports, and 13 Cypher descriptors) |
| M2 | IBM Multi-GIN with two 32-dimensional layers, ports, ego IDs, and reverse message passing |

The main M1 and M2 models train on the same 457 positives and 1,024 sampled
negatives, with seeds 42, 43, and 44.

## Explanation strategies

| Strategy | Evidence | Models |
| --- | --- | --- |
| E0 | `k` random context transactions (baseline) | M1, M2 |
| E1 | The `k` most recent earlier transactions of the two target accounts (Cypher) | M1, M2 |
| E2 | Cycles, then two-hop upstream chains, then inbound transfers `y → u` (Cypher) | M1, M2 |
| E3 | The `k` highest-ranked transactions from PGExplainer | M2 |
| E5 | Groups of target features (time, amount, ports, currency, format) | M1, M2 |
| E1+E5 | `k − 1` E1 transactions and the top E5 group | M1, M2 |
| G-structure | Greedy search over transactions and named groups | M1, M2 |
| G-full | Greedy search including feature groups and absences, such as a new relationship or an account with no history | M1, M2 |
| G\* | G-full with early stopping when the explanation alone preserves 90% of the original probability | M1, M2 |

Existing artifacts and Neo4j records store the G-full strategy as `G-complète`.
The code also uses `chemins` and `bruit` as stored keys for path and noise decoys.

We measure fidelity (Fid+, Fid−, and J = Fid+ − Fid− in log-odds), robust
fidelity (Zheng et al., ICLR 2024), correctness (precision, recall, and
intersection over union with the visible pattern), size, stability,
proxy measures of comprehensibility, and cost. See the [English paper](../article-en.pdf)
for formal definitions.

## Hypothesis results

| Hypothesis | Result |
| --- | --- |
| H1. The GNN beats the rules and performs similarly to gradient boosting. | M1 matches or exceeds M2 in AP. At the decision threshold, both have F1 close to the rules. |
| H2. Recent neighbors suffice for local patterns, and longer patterns require paths. | Path explanations improve recall for cycles only. |
| H3. Alternative paths make a short explanation less necessary. | Supported for M1, with a small effect. |
| H4. Faithful explanations can miss the actual pattern. | Supported by the main results and robustness checks. |
| H5. Guided selection improves the fidelity-size trade-off. | Fidelity improves and correctness falls. |

The correctness cohort contains 56 targets, including five cycles. There are
21 M2 and 30 M1 true alerts in the main analysis cohort. The weekday window
changes density, size, and prevalence together. Decoys are local to explained
targets, and undoing an absence depends on how its synthetic transaction is
constructed. Future experiments include LI-Small, independently varying size
and density, counterfactual explanations (E4), and verified verbalization.

## Source modules

| Module | Role |
| --- | --- |
| `data.py` | IBM data loading, splits, contexts, and strict ports |
| `neo4j_store.py` | Schema, import, export, stored explanations, and correctness query |
| `patterns.py` | Pattern ground truth |
| `descriptors.py` | Cypher neighborhood descriptors and independent Python calculation |
| `rules.py`, `tabular.py`, `model.py` | M0, M1 features, and the Multi-GIN adapter |
| `scorers.py` | M1 and M2 scoring on a modified context |
| `explainers/` | Cypher strategies, PGExplainer, attribute groups, absences, and guided search |
| `explanation_quality.py`, `evaluation.py` | Explanation and prediction metrics |
| `cohort.py`, `explain_run.py` | Shared explanation cohort and evaluation loop |
| `decoys.py`, `guidance.py` | Decoys and the explanation selection rule |
| `common.py`, `visualization.py` | Configuration, seeds, artifacts, and visualizations |
