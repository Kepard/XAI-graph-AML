# Research journal

Each entry records the question, experimental change, measurements, conclusion,
and decision. The commands regenerate the cited output files.

## Reproducing the prototype on a second machine (November 27, 2026)

**Question.** Do the previously documented prototype results reproduce on
another machine? The November 15 run is recorded in the repository history.

**Change.** The code and `configs/prototype.yaml` were identical. The second
machine ran on Apple Silicon (macOS, CPU, Python 3.12, PyTorch 2.4.1, PyG 2.6.1).

```bash
uv run --locked python scripts/prepare.py
uv run --locked python scripts/train.py
uv run --locked python scripts/explain.py
uv run --locked python scripts/explain.py --seed 43
uv run --locked python scripts/compare_explanations.py
```

**Measurements.** The source SHA-256 and dataset ID `de0b7a910a68a772` matched.
The dataset contained 100,560 transactions, including 31 illicit transactions
(23 / 5 / 3). The 12 tests and Ruff passed.

| Metric (`training.json`) | Documented | Reproduced |
|---|---:|---:|
| Best epoch | 5 | 5 |
| Validation AP, Multi-GIN | 0.01881 | 0.02100 |
| Test AP, Multi-GIN | 0.00200 | 0.00180 |
| Validation AP, logistic regression | 0.00186 | 0.00186 |
| Test AP, logistic regression | 0.00212 | 0.00212 |

| Mean over eight test cases (`pg_seed42`, `pg_seed43`) | Documented | Reproduced |
|---|---:|---:|
| Sufficiency gap PG (42 / 43) | 0.061 / 0.050 | 0.128 / 0.128 |
| Random sufficiency gap | 0.059 | 0.133 |
| Comprehensiveness PG (42 / 43) | 0.100 / 0.099 | 0.080 / 0.080 |
| Random comprehensiveness | 0.096 | 0.077 |
| Class preserved | 7 / 8 | 7 / 8 |
| Jaccard across seeds (nontrivial cases) | 0.667 | 0.944 |

**Conclusion.**

- Two successive training runs on one machine gave identical histories.
- Across platforms the logistic baseline matched exactly, while Multi-GIN
  scores and the cases selected for explanation differed.
- The qualitative results reproduced. Multi-GIN fell short of the test
  baseline, and PGExplainer performed similarly to same-size random selection.
- Seed-to-seed explanation stability depended strongly on the detector being
  explained, with Jaccard similarity of 0.667 on the first run and 0.944 on
  the second.

**Decision.** Report all subsequent measurements from one machine and describe
its setup. Keep the November 15 results as the first-run record. The next
iteration addresses the shortage of positives (two eligible test cases).

---

## Selecting a larger data window (November 27, 2026)

**Question.** Which window contains enough positives per split and pattern
while maintaining context coverage and remaining tractable on CPU? Can we
match pattern ground truth to transactions?

**Change.** We changed only the data and used the prototype model, training
procedure, and explainer.

- Download `HI-Small_Patterns.txt` with its checksum. Match it with
  `src/xai_aml/patterns.py` using exact equality on all IBM columns except the
  class label.
- Represent each attempt in the window as
  `(:Pattern {id, type, detail, tx_ids, lines_total, lines_matched, complete})`.
  Pattern nodes are stored separately and a test checks that ground truth
  stays out of model features.
- Compare six windows without training using `scripts/window_study.py`.
  Measure coverage on all positives and 300 sampled negatives per split.

```bash
uv run --locked python scripts/download_ibm.py
uv run --locked python scripts/window_study.py
uv run --locked python scripts/prepare.py --config configs/iter1.yaml
```

**Ground truth.** All 3,209 pattern lines in the source match exactly one
illicit transaction, with zero ambiguous, unmatched, or legitimate matches.
Of 5,177 positives, 3,209 are part of a pattern and 1,968 (38%) have no
pattern and are eligible only for fidelity evaluation. There are 370
attempts across eight types. Their median duration is 75 hours, and 65%
last over 48 hours.

**Windows.** Figures are from `outputs/window_study/window_study.md` with a
context cutoff of 1,000 edges.

| Window | Transactions | Positives (train / val / test) | Excluded test positives | Excluded test negatives | Patterns in test |
|---|---:|---:|---:|---:|---:|
| Prototype, Sep 1, 01:00–04:00 | 100,560 | 23 / 5 / 3 | 33% | 7% | 2 / 8 |
| Sep 1, 12 h | 401,626 | 81 / 38 / 21 | 33% | 11% | 6 / 8 |
| Sep 1, 24 h | 816,113 | 175 / 72 / 69 | 39% | 17% | 5 / 8 |
| Sep 1–3, 48 h | 1,547,534 | 370 / 195 / 151 | 33% | 28% | 8 / 8 |
| **Sep 3–5 (weekend), 48 h** | **414,812** | **457 / 188 / 153** | **7%** | **15%** | **8 / 8** |
| Sep 5–7, 48 h | 964,739 | 548 / 245 / 209 | 26% | 21% | 8 / 8 |

The prototype row reproduces the first run's counts (23 / 5 / 3 positives,
with five training positives and one test positive excluded) and serves as a
check on the script.

**Conclusion.**

- Window placement matters as much as duration. On September 1, only one
  in 3,460 transactions is illicit, compared with one in 520 over the weekend.
- The context cutoff disproportionately excludes test positives in windows
  starting September 1 (33–39% of positives versus 7–28% of negatives).
  Illicit accounts there transact with well-connected accounts. For the
  weekend, the exclusion rates are 7% and 15%, respectively.
- The weekend offers 153 test positives, including 98 in a pattern, all
  eight types, and a volume comparable to a 12-hour window. Test counts
  are FAN-OUT 16, FAN-IN 12, CYCLE 10, GATHER-SCATTER 20, SCATTER-GATHER 20,
  STACK 9, BIPARTITE 9, and RANDOM 2.
- Only 14 of the 124 attempts in the window are complete. Measure explanation
  correctness against the visible part of the pattern.

**Milestone J1 reached.** At least 50 test positives and multiple patterns.

**Decisions.**

- Use `configs/iter1.yaml`, from midnight September 3 to midnight September 5.
  In the 60/20/20 split, training ends at 04:48 on September 4 and validation
  at 14:24. Dataset `18d1de0fbc0c4389` contains 162,388 accounts and
  27 features because the categories observed in training differ from the
  prototype. Neo4j import and verification take about 90 seconds.
- Keep the 1,000-edge cutoff to isolate the effect of changing the window.
- STACK, BIPARTITE, and RANDOM have fewer than 10 test positives each.
  Also report local patterns (FAN-IN, FAN-OUT) and long patterns (the rest)
  as groups.
- Document lower legitimate traffic on weekends, the missing history
  before September 3, and partial patterns.
- Account for the roughly 77,000 validation and test contexts per split
  evaluated by `train.py`, up from 16,000 in the prototype.

---

## Representing transactions as nodes (November 27, 2026)

**Background.** A review of Topic 5 and the general assignment instructions
identified five gaps.

1. Neo4j served as storage. Topic 5, section 2 calls for a property graph
   designed around queries.
2. Contexts included future transactions, which section 2 rules out.
3. The first experiment omitted stability under small perturbations (section 6).
4. Section 4 includes property-based explanations, which the plan treated as
   optional.
5. The graph structure experiment (section 7) and the proposed method came
   at the end of the schedule.

We reordered the plan. This entry addresses the graph design. The next one
addresses temporal leakage.

**Question.** How can we model transactions so that explanations and
laundering patterns are objects in the graph and can link to their members?

**Change.** We changed the storage schema and kept the data, features, model,
and explainer fixed.

- The original schema used `(:Account)-[:TRANSACTION]->(:Account)`.
  Relationships cannot point to other relationships, so `:Pattern` and
  `:Explanation` stored lists of `tx_ids`.
- The new schema connects these objects through transaction nodes.

  ```text
  (:Account)-[:HELD_AT]->(:Bank)
  (:Account)-[:SENT]->(:Transaction)-[:TO]->(:Account)
  (:Transaction)-[:IN_PATTERN {line}]->(:Pattern)
  (:Explanation)-[:EXPLAINS]->(:Transaction)
  (:Explanation)-[:INCLUDES {rank, score}]->(:Transaction)
  ```

- Enforce uniqueness on `(dataset_id, id)` for each node label. Index
  transactions on `(dataset_id, timestamp)` and `(dataset_id, split)`.
- Reconstruct banks and accounts for PyG from `SENT` and `TO` relationships
  instead of duplicated properties. The round-trip check now verifies the
  graph as well.

**Measurements.**

- After removing and reimporting the two windows, exports are bit-for-bit
  identical for transactions, manifests, encoder, patterns, and tensors in
  all three splits.
- PGExplainer results for prototype seeds 42 and 43 match the previous
  entry except for timings.
- Import and verification of the selected window still take 70 seconds.
- Across both windows the graph has 515,372 `:Transaction`, 245,392
  `:Account`, 7,247 `:Bank`, 124 `:Pattern`, and 48 `:Explanation` nodes.

**Conclusion.** The schema change preserves the training data. A graph query
can compare an explanation with its pattern by following `INCLUDES` and
`IN_PATTERN` to shared `:Transaction` nodes.

**Decision.** Use this schema for Cypher rules, features, and explanations.
Add the proposed `(:Account)-[:PAID]->(:Account)` projection only if path
queries require it.

---

## Restricting contexts to past transactions (November 27, 2026)

**Question.** What is available at prediction time (Topic 5, section 2), and
what changes when we limit the model to that information?

**Read-only audit of model inputs.**

- The amount, currency, format, and timestamp are available when the
  transaction occurs. The encoder is fitted only on training data.
- The two-hop context used the entire visible graph in a split, including
  future transactions.
- IBM's `add_ports()` numbers neighbors in order of first appearance
  using an unstable sort. Neighbors that transact in the same minute are
  ordered arbitrarily, and appending future transactions can change that
  order. The ports of 8,086 training edges differ between the training and
  validation graphs. Every difference is a minute-level tie.
- 47.5% of positives and 66.7% of pattern transactions share a minute with
  another transaction of the same account, compared with 15.8% of negatives.

**Change.** We updated only the temporal rule (`data.temporal: strict`).

- `ContextIndex` takes the target plus its two-hop neighborhood among
  transactions from strictly earlier minutes. IBM timestamps have minute
  resolution and the CSV is unordered, so the target minute is excluded.
- Recompute ports under the same definition. In `strict_ports`, neighbors
  first appearing in the same minute share a port.
- The `retrospective` default still produces bit-for-bit prototype exports
  and the same window study results.
- `tests/test_temporal.py` compares all three rules against a brute-force
  reference, checks that strict contexts contain earlier minutes only,
  checks that future transactions cannot change strict ports, confirms
  agreement with IBM ports when there are no ties, and checks rejection of
  configurations that differ from the prepared data.

```bash
uv run --locked python scripts/window_study.py --config configs/context_study.yaml
uv run --locked python scripts/prepare.py --config configs/prototype_causal.yaml
uv run --locked python scripts/train.py --config configs/prototype_causal.yaml
uv run --locked python scripts/explain.py --config configs/prototype_causal.yaml
uv run --locked python scripts/prepare.py --config configs/iter2.yaml
```

**Context sizes.** Selected window, two hops, all positives and 300 sampled
negatives per split (`outputs/context_study/window_study.json`).

| Partition | Context | Median size (+ / −) | Share of future transactions (+ / −) | Excluded above 1.000 (+ / −) | Pattern positives with another pattern member visible | share with later transactions |
|---|---|---:|---:|---:|---:|---:|
| train | retrospective | 10 / 11 | 45% / 51% | 11% / 9% | 63% | 50% |
| train | strict | 4 / 4 | 0 | 8% / 6% | 42% | 0 |
| validation | retrospective | 17 / 14 | 15% / 15% | 9% / 8% | 80% | 17% |
| validation | strict | 12 / 12 | 0 | 8% / 8% | 75% | 0 |
| test | retrospective | 20 / 15 | 18% / 14% | 7% / 11% | 70% | 12% |
| test | strict | 15 / 12 | 0 | 7% / 11% | 65% | 0 |

The `inclusive` sensitivity check (including the target minute) is close to
the strict rule. Its median test context sizes are 16 / 12, and same-minute
transactions account for 7% / 1% of the contexts.

**Ports.** Compare `data/processed/iter2` with `iter1`.

- Ports change for 6.6% of training transactions, 7.2% of validation
  transactions, and 7.1% of test transactions. Ties take the lowest rank,
  so adjusted ports only decrease.
- The change affects 35% of training positives (160 of 457), 32% of
  validation positives, and 30% of test positives. Outgoing ports account
  for most changes because a fan-out sender makes several transfers in the
  same minute.

**Strict prototype.** Use the same window, data, and seed as the local
reference (`outputs/prototype_causal`).

| Metric | Retrospective | Strict |
|---|---:|---:|
| Excluded training contexts (including positives) | 63 (5) | 28 (1) |
| Best epoch | 5 | 1 |
| Validation AP, Multi-GIN / logistic regression | 0.0210 / 0.0019 | 0.0181 / 0.0025 |
| Test AP, Multi-GIN / logistic regression | 0.0018 / 0.0021 | 0.0006 / 0.0011 |
| Comprehensiveness PG / random (8 test cases) | 0.080 / 0.077 | 0.001 / 0.001 |
| Sufficiency gap PG / random | 0.128 / 0.133 | 0.029 / 0.029 |
| Class preserved | 7 / 8 | 5 / 8 |

Logistic regression uses no ports. Its results change because the
eligible training contexts change.

**Conclusion.**

- Retrospective training relied on context unavailable at prediction time.
  Roughly half of training context edges occur after the target, compared
  with 14–18% in test. Half of the pattern transactions visible to a
  training positive are in its future.
- The strict rule reduces median training context from 10 to four.
  It has less effect on test contexts, which already include most of
  the window's history. It removes the leakage difference between train
  and test.
- A causal explanation can cite only the earlier portion of a pattern.
  In test, 65% of pattern positives have another visible pattern
  transaction. For the rest, explanations can use target attributes or
  context outside the pattern.
- The strict prototype runs end to end and has only two eligible test
  positives. Removing context barely changes the predictions
  (comprehensiveness 0.001), which needs checking in the larger window.

**Milestone J2 reached.** Tests verify that contexts and ports use no future
information, and the measurements quantify the impact.

**Decisions.**

- Use `configs/iter2.yaml` (dataset `ccc478f125007695`) for later
  iterations. Its transactions match iteration 1 and import in 70 seconds.
- Use retrospective mode to reproduce the earlier runs.
- Measure correctness against pattern members that precede the target
  and are in its context.
- Neo4j now contains four datasets, with the prototype and iteration 1
  in retrospective mode, and the prototype and iteration 2 in strict mode.

---

## Measuring the local neighborhood (November 27, 2026)

**Question.** Does the prediction-time neighborhood differ by class and
pattern? Can Neo4j compute these descriptors efficiently?

**Change.** We added measurements without changing the model or data.

- `src/xai_aml/descriptors.py` computes 11 Cypher descriptors using minutes
  strictly earlier than the target u→v. Degree descriptors cover incoming
  and outgoing counts, distinct counterparties, and parallel u→v transfers.
  Cycle descriptors count paths v→…→u of one to three transfers that form
  cycles of length two to four with the target. Upstream descriptors count
  paths w→y→u of two transfers.
- Quantified path patterns enforce chronological order. Counts have a
  cutoff of 1,000.
- Context size follows the model's strict `ContextIndex`.
- Sample all positives and 300 negatives per split, totaling 1,698
  transactions with 798 positives.
- Independently recompute the Cypher degree features in pandas to check
  exact agreement. An integration test covers every descriptor on a small
  hand-built graph with an ordered cycle, a parallel transfer, and same-minute
  and future transactions. Repeated runs give identical results.

```bash
uv run --locked python scripts/descriptors.py --config configs/iter2.yaml
```

**Measurements.** From `outputs/iter2/descriptors.md`. Values are medians
except for proportions.

| Group | n | Sender out-degree | Recipient in-degree | Sender / recipient counterparties | Prior parallel transfer ≥ 1 | Cycle ≥ 1 | Upstream path ≥ 1 | Context |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Negatives | 900 | 4 | 2 | 1 / 1 | 81% | 3% | 15% | 8 |
| Positives outside patterns | 347 | 0 | 1 | 0 / 1 | 15% | 1% | 3% | 2 |
| FAN-OUT | 67 | 3 | 0 | 3 / 0 | 4% | 4% | 48% | 10 |
| FAN-IN | 46 | 0 | 4 | 0 / 2 | 9% | 9% | 17% | 13 |
| CYCLE | 45 | 0 | 0 | 0 / 0 | 7% | 7% | 51% | 4 |
| GATHER-SCATTER | 83 | 0 | 2 | 0 / 2 | 5% | 13% | 24% | 11 |
| SCATTER-GATHER | 83 | 2 | 0 | 2 / 0 | 2% | 2% | 47% | 13 |
| STACK | 67 | 0 | 0 | 0 / 0 | 6% | 4% | 19% | 4 |
| BIPARTITE | 43 | 0 | 0 | 0 / 0 | 2% | 2% | 5% | 4 |
| RANDOM | 17 | 0 | 0 | 0 / 0 | 6% | 18% | 35% | 6 |

All path counts fall below the cutoff. Neither account has a prior
transaction in 23% of positive cases and 7% of negative cases.

**Cost.**

- Over 1,698 transactions in batches of 200, degree queries take 1.32
  seconds (0.8 ms per transaction), cycles 0.27 seconds, and upstream
  paths 0.14 seconds.
- `PROFILE` on the target with the best-connected accounts reports 684
  database hits for degrees, 15,551 for cycles, and 950 for upstream
  paths. Each query takes at most 31 ms.
- The median case takes 100, 72, and 18 hits, respectively. Path cost
  rises with account degree.

**Conclusion.**

- Legitimate traffic repeats, while laundering creates new relationships.
  A prior payment to the same recipient exists for 81% of negatives and
  2–9% of pattern transactions. Missing history before September 3 can
  make an existing relationship look new.
- The causal neighborhood reflects pattern shape. A FAN-OUT sender has
  sent a median of three earlier branches. A FAN-IN recipient has
  received a median of four transfers. Layered patterns (FAN-OUT, CYCLE,
  and SCATTER-GATHER) have an upstream path about half the time, versus
  15% for negatives.
- Cycles are rarely visible at prediction time. Only the closing
  transaction can see the cycle and the window cuts off some patterns.
  A visible cycle closes for 7% of CYCLE transactions and 3% of negatives.
  Cycle rules have low recall, and help explain the transaction that
  closes the cycle after the fact.
- CYCLE, STACK, and BIPARTITE have median contexts of four transactions,
  giving subgraph explainers few candidates.
- Neo4j takes under a millisecond per transaction for each descriptor
  family. Covering roughly 155,000 M1 targets would take about three minutes.

**Decisions.**

- Use descriptors to break down explanation results in iteration 4 and to
  learn a selection rule in iteration 6. Test whether the most faithful
  strategy varies by pattern.
- Use degrees, counterparties, parallel transfers, and upstream paths as
  M1's Cypher features. Build M0 around degree and new relationships,
  with cycles as additional evidence.
- The `SENT` and `TO` relationships support length-three paths at low
  cost. Omit the redundant `(:Account)-[:PAID]->(:Account)` projection.

---

## Comparing predictors of increasing complexity (November 28, 2026)

**Question.** Do the models learn enough to support explanation (Topic 5,
section 3, H1)? Does graph structure provide signal beyond transaction
attributes? The strict prototype barely changed when its context was
removed. Does M2 use context in the larger study?

**Change.** Keep the strict data (`iter2`) and M2 settings fixed. Compare
models under the same evaluation.

- `training_selection` draws the 457 training positives and 1,024
  negatives for each seed (42, 43, 44). M2 additionally excludes
  contexts above 1,000 edges, including 36 positives.
- M0 counts five rules based on Cypher descriptors (outgoing fan-out
  ≥ d1, incoming fan-in ≥ d2, new relationship, upstream chain, cycle).
  Validation AP selects d1 = d2 = 5. The standalone
  `outputs/iter3/m0/rules/rules.cypher` query returns the same scores as
  Python for all 77,397 test targets.
- M1 uses `HistGradientBoostingClassifier` with either the 25 transaction
  attributes or 40 features including strict ports and 13 Cypher
  descriptors. Two new recency descriptors measure minutes since the
  last earlier transaction of each account. Aggregated amounts are
  excluded because they would mix currencies.
- M2 uses the prototype configuration. Reconstruct validation and test
  contexts in batches to avoid holding 154,000 contexts in memory.
  Regenerated prototype outputs remain bit-for-bit identical. A
  target-only diagnostic masks every message except those of the target.
- `compare_models.py` uses the targets for which M2 can build a context
  (66,804 validation and 67,102 test, including 143 test positives at
  0.21% prevalence). The threshold maximizes validation F1 and is applied
  to test. Report the mean and standard deviation across seeds.

```bash
uv run --locked python scripts/features.py --config configs/iter3.yaml
uv run --locked python scripts/rules.py --config configs/iter3.yaml
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml
for seed in 42 43 44; do uv run --locked python scripts/train.py --config configs/iter3.yaml --seed $seed; done
uv run --locked python scripts/compare_models.py --config configs/iter3.yaml
```

**Measurements.** From `outputs/iter3/models.md`. Scores are on test
except validation AP.

| Model | Validation AP | Test AP | F1 | Precision | Recall | Recall at precision ≥ 0.2 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.003 | 0.002 | 0.005 | 0.003 | — | 0 |
| M0 rules | 0.020 | 0.029 | 0.136 | 0.122 | 0.154 | 0.007 |
| Logistic regression, attributes | 0.024 ± 0.000 | 0.022 ± 0.000 | 0.050 | 0.026 | 0.459 | 0 |
| M1, attributes | 0.035 ± 0.002 | 0.028 ± 0.001 | 0.069 | 0.042 | 0.245 | 0 |
| **M1, attributes + graph** | 0.146 ± 0.063 | **0.111 ± 0.058** | 0.155 ± 0.094 | 0.173 | 0.193 | 0.091 |
| **M2 Multi-GIN** | 0.104 ± 0.036 | **0.075 ± 0.018** | 0.133 ± 0.034 | 0.104 | 0.207 | 0.040 |
| M2, target only | 0.025 ± 0.004 | 0.028 ± 0.006 | 0.051 | 0.029 | 0.319 | 0.002 |

The random baseline's validation threshold produces 431–52,598 alerts
depending on seed, so its recall is uninformative.

For test AP by group, score the group's positives against all negatives.

| Model | All (143) | Local (FAN-IN, FAN-OUT, 27) | Long (67) | Outside patterns (49) |
|---|---:|---:|---:|---:|
| M0 rules | 0.029 | 0.013 | 0.024 | 0.003 |
| M1, attributes | 0.028 | 0.012 | 0.016 | 0.005 |
| M1, attributes + graph | 0.111 | 0.069 | 0.081 | 0.017 |
| M2 Multi-GIN | 0.075 | 0.044 | 0.051 | 0.014 |
| M2, target only | 0.028 | 0.014 | 0.017 | 0.005 |

`models.md` also reports the eight pattern types. There are 9–20 positives
per type, and seed-to-seed variation is comparable to the averages.

**M0 rule activation rates on test.**

| Rule | Positives | Negatives |
|---|---:|---:|
| New relationship | 91% | 5% |
| Upstream chain | 34% | 16% |
| Fan-in ≥ 5 | 14% | 3% |
| Cycle | 9% | 2% |
| Fan-out ≥ 5 | 13% | 14% |

The validation threshold of at least three rules produces 180 test alerts.

**Cost.**

- Computing Cypher descriptors for 414,812 transactions takes 537 seconds.
  Degrees cost 0.70 ms per transaction, recency 0.55 ms, and cycles
  and upstream paths together 0.04 ms.
- The timings were measured while M2 trained. Degree cost is similar to
  the unloaded measurement in iteration 2 (0.78 ms per transaction).
- The most active account (14,880 outgoing transfers) takes 148,853
  database hits and 67 ms to compute degrees. Path counts stay below
  the cutoff.
- The independent pandas degree and recency calculations match for all
  414,812 transactions.
- The M0 query takes 35 seconds on the entire test set.
- M2 takes six minutes and 45 seconds per seed with all three seeds
  running in parallel. Each M1 fit takes under a second.

**Conclusion.**

- **Milestone J3 reached.** M1 (0.111 ± 0.058) and M2 (0.075 ± 0.018)
  outperform M0 (0.029) and the random baseline (0.002) on test AP,
  even after subtracting one standard deviation. Their mean AP is
  2.6–3.8 times that of the rules.
- F1 at the decision threshold remains similar (0.16 for M1, 0.13 for
  M2, and 0.14 for the rules). At best, one alert in six is correct.
- Graph structure supplies most of the predictive signal. Transaction
  features alone have AP of 0.022–0.028. Adding Cypher descriptors
  quadruples M1's AP. Masking M2's context divides its AP by 2.7
  (0.075 to 0.028), so context is worth explaining on this model.
- The new-relationship rule is most discriminating (91% of positives,
  5% of negatives). The outgoing fan-out rule triggers for 13% of
  positives and 14% of negatives because many legitimate accounts pay
  numerous recipients.
- Every model performs poorly on positives outside recorded patterns
  (AP ≤ 0.017). Differences between local and long patterns are small
  relative to variation across seeds.
- M1's test AP varies from 0.075 to 0.178 across seeds, with 1,481
  training examples. M2 is less variable. Its best epochs (16–19 out
  of 20) suggest room for additional training.
- Context exclusions have little effect on M0. Its AP on all test
  targets is 0.028, compared with 0.029 on eligible ones.

**Decisions.**

- Explain M1 for its AP and M2 for its use of context. Select each by
  validation AP alone, yielding M2 seed 43 (0.134) and M1 seed 42 (0.208).
- Keep additional negative sampling as a possible isolated change if
  needed for the explanation results.
- Evaluate fidelity alone for cases outside recorded patterns.
- Use M0's rules as an interpretable reference for comprehensibility.

---

## Comparing explanation strategies (November 28, 2026)

**Question.** Which evidence faithfully explains a prediction (Topic 5,
sections 4–6), and which evidence recovers the actual pattern (H2, H4)?
Compare recent neighbors, paths, learned subgraphs, and features.

**Change.** Keep M2 seed 43, M1 seed 42, and strict `iter2` data fixed.
Add explainers and measurements using the protocol committed in
`configs/iter4.yaml` before observing results.

- The planned cohort of 25 true positives per pattern is unavailable
  because M2 detects only 25 of the 143 eligible laundering transactions.
  Explain the score for all 143 in both models and 50 sampled false
  alerts per model. Twenty laundering transactions have no context and
  26 have at most five context transactions. Fidelity comparisons use
  the 97 with more than five candidates.
- Remove a transaction from the visible graph while keeping target
  features and ports fixed. M2 masks its messages in both directions
  at every layer. A test verifies equivalence to deleting the edge.
  M1 recomputes 13 descriptors in Python. On the full context this
  matches Cypher exactly for every target and 5,533 control contexts.
- With a budget of five transactions, E0 draws random context evidence
  and serves as a size-matched baseline with 10 draws. E1 selects the
  five most recent earlier transactions of the target accounts in Cypher.
  E2 takes temporal cycles v⇝u, then upstream chains w→y→u, then y→u
  transfers, including a path only if it fits within the remaining budget.
  E3 trains PGExplainer for M2 on 64 training contexts. Seed 42 is primary,
  and seed 43 measures stability. E5 selects the target feature group
  (time, amount, ports, currency, format) whose replacement causes the
  largest drop, averaging over 10 training donors.
- Measure fidelity (Fid+ = f(G) − f(G \ E) and Fid− = f(G) − f(E ∪ target))
  in probabilities and log-odds. Scores are concentrated near one, with
  thresholds of 0.988 for M2 and 0.996 for M1.
- Record whether the alert is lost without E or retained with E alone,
  explanation size and connectivity, recognizable structure (cycle,
  fan-out or fan-in, upstream chain), and cost.
- Measure stability after removing 5% of uncited legitimate transactions
  and measure Jaccard similarity across seeds.
- Compute correctness in Cypher with `INCLUDES` and `IN_PATTERN` and
  verify the result in Python on 696 explanations.

```bash
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml   # saves M1
uv run --locked python scripts/explain_strategies.py --config configs/iter4.yaml
uv run --locked python scripts/explanation_report.py --config configs/iter4.yaml
```

**Measurements.** From `outputs/iter4/explanations.md`. The comparison
covers 97 laundering targets with more than five context candidates.
Fidelity is in log-odds.

| Model | Strategy | Fid+ | E0 control Fid+ | Fid− | Size | Connected | Recognizable structure | Jaccard under perturbation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | Full context | −2.90 | — | 0 | 38.1 | — | — | — |
| M2 | E1 recent neighbors | −1.52 | −0.65 | −1.29 | 4.6 | 100% | 80% | 1 |
| M2 | E2 paths | −0.32 | −0.30 | −2.62 | 2.7 | 100% | 67% | 1 |
| M2 | E3 PGExplainer (seed 42) | −0.43 | −0.67 | −2.39 | 5.0 | 45% | 53% | 0.90 |
| M2 | E3 PGExplainer (seed 43) | −0.61 | −0.67 | −2.24 | 5.0 | 42% | 45% | — |
| M2 | E5 features (one group) | **7.50** | 2.14 | 2.83 | 1 | — | — | 1 |
| M1 | Full context | 0.74 | — | 0 | 38.1 | — | — | — |
| M1 | E1 recent neighbors | **0.58** | −0.04 | −0.23 | 4.6 | 100% | 80% | 1 |
| M1 | E2 paths | 0.07 | −0.01 | 0.04 | 2.7 | 100% | 67% | 1 |
| M1 | E5 features (one group) | **6.11** | 1.51 | 1.25 | 1 | — | — | 1 |

E1 and E2 are stable by construction under perturbations outside the
explanation, as verified by a test.

**Alert decisions.** Detected laundering transactions with more than five
context candidates (21 for M2 and 30 for M1).

| Model | Strategy | Alert lost without E | Alert retained with E alone |
|---|---|---:|---:|
| M2 | E0 | 5% | 86% |
| M2 | E1 | 10% | 81% |
| M2 | E3 (seed 42) | 19% | 95% |
| M2 | E5 | 100% | 0% |
| M1 | E0 | 13% | 47% |
| M1 | E1 | **60%** | **97%** |
| M1 | E2 | 30% | 60% |
| M1 | E5 | 100% | 0% |

**Milestone J4.** Paired difference between Fid+ and the random control,
with 95% bootstrap confidence intervals.

| Model | Strategy | Probability | Log-odds |
|---|---|---|---|
| M1 | E1 | **+0.021 [0.006, 0.038]** | +0.62 [0.39, 0.84] |
| M1 | E2 | +0.002 [−0.005, 0.009] | +0.08 [−0.06, 0.23] |
| M2 | E1 | −0.054 [−0.091, −0.024] | −0.87 [−1.09, −0.66] |
| M2 | E2 | −0.009 [−0.036, 0.013] | −0.02 [−0.20, 0.15] |
| M2 | E3 (seed 42) | +0.021 [−0.002, 0.040] | +0.25 [0.07, 0.40] |
| M2 | E3 (seed 43) | +0.010 [−0.012, 0.030] | +0.06 [−0.12, 0.23] |

**Correctness.** Sixty laundering transactions have at least one other
pattern member in context. The two-hop context includes 89% of the earlier
portion of their patterns. E1 and E2 are model-independent.

| Strategy | Precision | Recall | IoU | Recall, local (19) | Recall, long (41) | Recall, CYCLE (5) |
|---|---:|---:|---:|---:|---:|---:|
| E0 random | 0.20 | 0.28 | 0.14 | 0.23 | 0.30 | 0.40 |
| **E1 recent neighbors** | **0.47** | **0.52** | **0.34** | 0.57 | 0.50 | 0.43 |
| E2 paths | 0.12 | 0.14 | 0.07 | 0.05 | 0.19 | 0.63 |
| E3 (seed 42) | 0.31 | 0.44 | 0.22 | 0.45 | 0.44 | 0.63 |
| E3 (seed 43) | 0.17 | 0.25 | 0.12 | 0.24 | 0.26 | 0.33 |

**E5 features.** Mean log-odds drop on the 143 laundering transactions.

| Model | Format | Ports | Amount | Time | Currency | All features | Full context |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | 7.72 | 2.27 | 0.53 | 0.31 | −0.10 | 11.16 | −2.23 |
| M1 | 5.80 | −0.12 | 1.44 | 0.27 | −0.02 | 7.25 | 0.53 |

Format is selected for 83% of laundering cases for M2 and 97% for M1.
ACH occurs in 91% of the window's laundering transactions and 14% of
its legitimate transactions.

**How context changes suspicion.**

- M2 scores all 118 missed laundering cases higher when the whole context
  is removed, with mean Fid+ of −2.52 log-odds. The effect is weaker
  for the 25 detected cases (−0.90).
- M1's context increases the score for all 32 detected laundering cases,
  by 1.79 log-odds on average.

**Cost.**

- Batched Cypher queries take 0.18 ms for E1 and 0.13 ms for E2 per
  target, with no model calls. `PROFILE` on the largest context (613
  edges) gives 81 and 110 database hits.
- PGExplainer takes 1.3 seconds of training per seed, then 0.4 ms and
  one model call per explanation.
- E5 takes 2–3.5 ms and 50 model calls.
- Neo4j writes 1,704 explanations in 0.4 seconds and evaluates
  correctness in 0.04 seconds. Both models' explanations and
  measurements take 17 seconds in total.

**Conclusion.**

- J4 holds for M1, whose E1 Fid+ beats a size-matched random control
  with a confidence interval above zero. For M2, PGExplainer beats
  random only in log-odds and only for seed 42.
- Payment format is the most faithful feature for both models (Q1).
  Replacing it removes all true alerts in the analysis (21 for M2,
  30 for M1).
- Among transaction explanations, E1 best recovers the pattern for
  both models. It is connected, uses 4.6 transactions on average,
  and has more than twice the random precision (0.47) and IoU (0.34).
  Removing it loses 60% of M1's true alerts. Keeping it alone
  preserves 97%.
- The data partly contradict H2. E1 performs similarly on local and
  long patterns (0.57 and 0.50 recall). The visible part of a long
  pattern chiefly involves the target accounts. Paths help for cycles
  (0.63 recall over five cases). Elsewhere path precision is 0.12
  versus 0.20 for random because upstream chains rarely follow the
  pattern.
- The result supports H4. The most faithful evidence, ACH format,
  is a simulator shortcut and reveals little about the pattern.
- Removing context tends to increase suspicion for M2, even with
  random removals. The model also relies on absences such as no
  history or a new relationship, which a subset of observed
  transactions cannot express. PGExplainer is stable to perturbations
  (Jaccard 0.90) and less stable across seeds (0.53).
- E1 combines low cost (0.2 ms and no model calls), readability
  (connected and recognizable in 80% of cases), and correctness.
  It is faithful to the model that uses local features, M1. E3
  adds training and model calls without a fidelity gain.
- There are only 21 and 30 analyzable true alerts and 1–18 cases
  per pattern type. Robust fidelity was outside this milestone and
  M2's behavior warrants checking it later.

**Decisions for iteration 5.**

- Combine feature groups such as format, groups of E1 neighbors by
  account and direction, E2 cycles, and absences such as M0's new
  relationship. Removing transactions cannot express an absence.
- Focus the structural explanation on M1. Use M2 as a case where
  sufficiency helps more than necessity.
- Report E3 across both seeds.
- Vary the budget with the same cohort and controls.

---

## Guided explanation and budget (November 28, 2026)

**Question.** Does a fidelity-guided search over named units improve on fixed
strategies at the same budget (H5, Topic 5, section 8)? What size is needed,
and at what cost (section 6, Q4)?

**Change.** Use the same models, cohort, and removal operation as iteration 4.
Vary the budget from one to 20 items and separately evaluate greedy search.
Each step adds the item with the largest increase in J = Fid+ − Fid− in
log-odds. We committed `configs/iter5.yaml` before seeing results.

- An item can be a transaction, a group of target features, or an absence.
  To test a transaction's necessity, remove it. To test its sufficiency,
  keep it alone. To undo a feature group, replace it with values from a
  training donor. For sufficiency, replace groups left out of the
  explanation. To undo an absence (new relationship, sender or recipient
  without history), add a synthetic earlier transaction 12 minutes before
  the target on the sender side or 10 minutes before on the recipient
  side. These are median delays measured in training.
- Named units are extracted by `UNITS` in Cypher and verified in Python.
  They include outgoing fan-out from u, incoming transfers to u, fan-in to v,
  outgoing transfers from v, previous transfers u→v, and E2 cycles and
  upstream chains.
- G-structure uses transactions and groups with fixed-feature Fid−.
  Comparing it with E0–E3 isolates the search. G-full adds features and
  absences with full Fid−. Compare it with E5 and the fixed E1+E5 rule
  (top feature and recent neighbors). G* is G-full with early stopping
  when the explanation alone maintains 90% of the score within 20 items.
- Use ten training donors for search and ten separate donors for evaluation
  to test whether the improvement generalizes.

```bash
uv run --locked python scripts/explain_budget.py --config configs/iter5.yaml
uv run --locked python scripts/budget_report.py --config configs/iter5.yaml
```

**Measurements.** From `outputs/iter5/explanations.md` and
`outputs/iter5/figures/`. The comparison uses 97 laundering cases with more
than five context candidates at k = 5. Correctness is evaluated on the 56
with a visible pattern member. E3 averages two seeds.

| Model | Strategy | Fixed-feature J | Full J | Items | Pattern recall | Precision | Time (ms) | Jaccard under perturbation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | E1 recent neighbors | −0.23 | −12.05 | 4.6 | **0.49** | 0.45 | 0.03 | 1 |
| M2 | E3 PGExplainer | 1.80 | −9.98 | 5.0 | 0.30 | 0.22 | 0.4 | 0.89 |
| M2 | G-structure | **3.29** | −8.82 | 3.8 | 0.21 | 0.22 | 23 | 0.87 |
| M2 | E5 features | 14.05 | 14.05 | 5.0 | — | — | 3 | 1 |
| M2 | E1+E5 | 8.79 | 6.66 | 4.8 | 0.40 | 0.44 | 3 | 1 |
| M2 | G-full | 19.44 | **19.23** | 5.0 | 0.00 | 0.06 | 112 | 0.98 |
| M2 | G* (variable size) | 15.67 | 14.20 | 2.6 | 0.09 | 0.40 | 55 | 0.97 |
| M1 | E1 recent neighbors | 0.81 | −8.46 | 4.6 | **0.49** | 0.45 | 0.03 | 1 |
| M1 | G-structure | **1.89** | −7.80 | 3.3 | 0.37 | 0.42 | 28 | 0.95 |
| M1 | E5 features | 8.22 | 8.22 | 5.0 | — | — | 7 | 1 |
| M1 | E1+E5 | 7.90 | 6.08 | 4.8 | 0.40 | 0.44 | 7 | 1 |
| M1 | G-full | 11.96 | **12.45** | 5.0 | 0.15 | 0.40 | 51 | 0.97 |
| M1 | G* (variable size) | 9.50 | 9.62 | 2.9 | 0.04 | 0.33 | 37 | 0.98 |

**Full J by budget, on the same cohort.**

| Model | Strategy | k = 1 | k = 3 | k = 5 | k = 10 | k = 20 |
|---|---|---:|---:|---:|---:|---:|
| M2 | E1+E5 | 9.31 | 8.01 | 6.66 | 4.32 | 2.84 |
| M2 | G-full | 9.34 | 17.83 | 19.23 | 19.71 | 19.78 |
| M1 | E1+E5 | 5.49 | 6.04 | 6.08 | 5.45 | 4.88 |
| M1 | G-full | 5.46 | 10.69 | 12.45 | 13.28 | 13.62 |

With fixed features, M2's E1 J falls from 2.01 to −2.74 as k goes from
one to 20. The additional context is evidence that lowers suspicion.

**Milestone J5.** Paired differences at k = 5 with 95% bootstrap intervals.

| Model | Comparison | Difference in J | 95% CI | Median time |
|---|---|---:|---|---:|
| M2 | G-full − E1+E5 | +12.57 | [11.46, 13.69] | 79 ms |
| M1 | G-full − E1+E5 | +6.37 | [5.85, 6.84] | 42 ms |
| M2 | G-structure − E3 | +1.50 | [1.13, 1.92] | 11 ms |
| M1 | G-structure − E1 | +1.07 | [0.72, 1.50] | 21 ms |

**G* size and selected evidence.**

| Model | Targets | Items (median) | ≤ 3 items | Includes format | Includes an absence | Includes a named group |
|---|---|---:|---:|---:|---:|---:|
| M2 | detected laundering (25) | 2 | 84% | 100% | 44% | 8% |
| M2 | missed laundering (118) | 2 | 88% | 93% | 31% | 4% |
| M2 | false alerts (50) | 2 | 96% | 100% | 46% | 4% |
| M1 | detected laundering (32) | 2 | 100% | 100% | 38% | 0% |
| M1 | missed laundering (111) | 3 | 74% | 98% | 63% | 10% |
| M1 | false alerts (50) | 3 | 98% | 100% | 74% | 2% |

Beyond payment format, M1 selects amount for 71–96% of laundering cases,
depending on pattern group, and often selects a new relationship (12% of
FAN-OUT cases and 78% of cases outside a pattern). M2 selects ports in
35–52% of cases by target group, including 85% of GATHER-SCATTER, and a
new relationship for 9–56% of cases by pattern. Both rarely select cycles
or chains.

**Alert decisions.** Among detected cases with context larger than five,
G* preserves 90% of the score in 98–100% of cases, but 90% of 0.99 falls
below the decision thresholds of 0.988 and 0.996. G-full at k = 5
preserves the alert in 52% of cases for M2 and 83% for M1. Removing all
of its evidence drops every alert.

**Cost.**

- Cypher takes 0.01–0.03 seconds per budget for E1 and E2 over 242 targets
  and 0.02 seconds for named units.
- G-structure takes 20–30 ms and 160–200 evaluations per explanation.
  G-full takes 20–200 ms and about 2,000 evaluations. The search costs
  1,000–10,000 times more than E1 (0.03 ms) and 3–30 times more than E5
  (3–7 ms).
- The experiment takes about six minutes, including 339 seconds for the
  explanations and their measurements.
- At k = 5, E1, E2, and E3 reproduce iteration 4 fidelity on 990
  explanations. Cypher and Python correctness agree on 1,636 explanations.

**Conclusion.**

- J5 holds. G-full beats E1+E5 by 6–13 log-odds on held-out donors
  and takes under 0.1 seconds per explanation for this comparison.
  J is the search objective, so the result mainly shows the gain
  generalizes to donors outside the search set.
- Fidelity-guided selection favors shortcuts (Q2, H4). The most faithful
  explanations use two or three items (format, amount for M1 or ports
  for M2, and often a new relationship) and rarely include transactions.
  At k = 5, G-full recall is 0.00 for M2 and 0.15 for M1, versus 0.49
  for E1. The explanation faithfully reflects what the models learned
  from the simulation while missing the laundering pattern.
- The trade-off also appears within structure-only approaches.
  G-structure beats E1 and E3 in J, and recovers less of the pattern
  than E1 (0.21 and 0.37 recall, compared with 0.49).
- Three to five items deliver most of the gain for mixed explanations
  (Q4). For M2, G-full levels off at k = 5. For M1 it gains only 1.2
  log-odds between k = 5 and 20. Extra neighbors worsen E1+E5.
  Guided search stays under 0.2 seconds. With fixed features, extra
  context reduces M2 explanation fidelity because it lowers suspicion.
- Guided explanations show Jaccard similarity of 0.87–0.98 under
  perturbation. PGExplainer has 0.89 under perturbation and 0.53 across
  seeds at k = 5.
- Automatic selection works at low cost when the goal is fidelity (Q5).
  The actual pattern is unavailable at prediction time, so correctness
  can only be evaluated against ground truth afterward.
- The absence intervention assumes one delay and donor features.
  Correctness has 56 cases, with 21 and 30 true alerts in the comparison.
  Robust fidelity remains to be calculated.

**Decisions.**

- In 6c, test whether local descriptors can tell when E1 or G-structure
  is faithful enough to favor it over a feature explanation and recover
  more of the pattern.
- After 6a, measure redundancy for G-structure (step 5c). G-full
  contains very few transactions.
- Use the guided method, the budget curves, and the shortcut result
  for experiment 3 of the paper and the answers to Q4 and Q5.

---

## Varying graph structure (November 28, 2026)

**Question.** Does explanation quality depend on graph structure (Topic 5,
section 7, Q3)? H3 predicts that more alternative paths lower Fid+ for a
compact explanation at fixed size.

We compare a new window with retrained models (6a), and add local decoys
with frozen models (6b). We committed `configs/iter6a.yaml` and
`configs/iter6b.yaml` before seeing the results.

**Shared implementation.** We extracted the iteration 5 explanation loop
into `src/xai_aml/explain_run.py` to run it on different graphs or databases.
Repeating iteration 5 with this code gives identical results except
timings. We also added the score with all context removed, which agrees
with iteration 4 to within 3 × 10⁻⁶. Reading the 965,000 weekday transactions
in one query exhausted the 1 GB Neo4j heap and stopped the database.
`fetch_transactions` now reads in six-hour batches, reproducing the
weekend results in 14 seconds.

### 6a. Weekdays (September 5–7), with retraining

**Change.** Keep the chronological 60/20/20 split. Prepare and import the new
window, compute Cypher descriptors, rerun M0, train M1 and M2 across three
seeds, and rerun iteration 5 explanations. Validation AP selects M2 seed
42 and M1 seed 44.

```bash
uv run --locked python scripts/structure_report.py --part 6a   # after running the weekday pipeline
```

**Graph comparisons.** Cypher results from `outputs/iter6a/windows.md`.

| Characteristic | Weekend | Weekdays |
|---|---:|---:|
| Transactions | 414,812 | 964,739 |
| Accounts | 162,388 | 234,947 |
| Transactions per account | 2.55 | 4.11 |
| Prevalence | 0.19% | 0.10% |
| Median strict cohort context (90th percentile) | 8 (31) | 32 (92) |
| Excluded test targets (context > 1.000 edges) | 13% | 23% |
| Excluded test laundering | 10 of 153 | 55 of 209 |
| Laundering: new relationship / sender without history | 94% / 42% | 97% / 31% |

**Prediction.** Test AP across three seeds.

| Model | Weekend | Weekdays |
|---|---:|---:|
| Random | 0.002 | 0.001 |
| M0 rules | 0.029 | 0.019 |
| M1 | 0.111 ± 0.058 | 0.087 ± 0.026 |
| M2 | 0.075 ± 0.018 | 0.052 ± 0.019 |
| M2 target only | 0.028 | 0.015 |

**Predefined replication criteria.**

- R1–R6 reproduce on weekdays. M1 and M2 beat M0 and random (R1), M2 uses
  context (R2), format leads for 98–100% of true alerts (R3), E1 has the
  best structural recall (R4), G-full beats E1+E5 by 12.7 (M2) and
  8.3 (M1) log-odds for J5 (R5), and the guided method recovers less
  of the pattern than E1 (R6).
- R7 fails to reproduce. M2's context lowers suspicion for 25% of weekday
  targets, compared with 84% on the weekend.

**Explanations at k = 5.** Laundering transactions with more than five
context candidates (97 weekend and 137 weekday).

| Model | Strategy | Fid+ (weekend → weekdays) | Fixed-feature J | Full J | Pattern recall |
|---|---|---:|---:|---:|---:|
| M2 | E1 | −1.52 → 0.12 | −0.23 → −0.55 | −12.1 → −11.8 | 0.49 → 0.47 |
| M2 | E3 | −0.52 → 0.10 | 1.80 → −0.48 | −10.0 → −11.5 | 0.30 → **0.00** |
| M2 | G-structure | 0.27 → 0.65 | 3.29 → 0.82 | −8.8 → −10.7 | 0.21 → 0.30 |
| M2 | G-full | 16.7 → 16.0 | 19.4 → 15.5 | 19.2 → 15.1 | 0.00 → 0.02 |
| M1 | E1 | 0.58 → −0.05 | 0.81 → −0.20 | −8.5 → −10.2 | 0.49 → 0.47 |
| M1 | G-structure | 0.77 → 0.52 | 1.89 → 1.41 | −7.8 → −9.4 | 0.37 → 0.23 |
| M1 | G-full | 11.3 → 12.6 | 12.0 → 13.2 | 12.5 → 12.8 | 0.15 → 0.12 |

- For weekday M2, G* almost always stops after format. Further items
  fail to increase J and the sufficiency threshold is reached in only
  2–5% of cases. M1 still uses two or three items.
- For weekday E3, both PGExplainer seeds train normally and agree
  better than on the weekend (Jaccard 0.80 versus 0.53). On both windows
  the share of selected transactions touching u or v is about 39%.
  On weekdays none overlap with E1 and none belong to the pattern.
- Cypher descriptors take 3.4 ms per transaction versus 1.3 ms on the
  weekend. The most active account sends 37,322 transfers. Explanations
  take eight minutes versus six.

### 6b. Local decoys with frozen models (H3 and redundancy)

**Change.** Alter the graph only. Keep M2 seed 43, M1 seed 42, PGExplainer,
cohort, and thresholds from iteration 5, with checksums verified.

- `src/xai_aml/decoys.py` creates synthetic legitimate transactions.
  An alternative-path decoy creates an upstream chain by adding x→y
  within the hour before an existing y→u, or creates a cycle by adding
  a→b between the times of v→a and b→u. The matched noise control adds
  y→z from a neighbor to an account that never paid a target. It closes
  no paths and M1's features are insensitive to it by construction.
- Each decoy uses features drawn from legitimate training transfers,
  has label 0 and no pattern, and leaves target accounts untouched.
  Target features, ports, degrees, and absences therefore stay fixed.
  Nested levels add 0%, 25%, 50%, or 100% of the target context size.
- An alternative path needs an incoming payment to u from an account
  outside the target set. This holds for 61 M1 targets and 54 M2
  targets, including 44 laundering cases (about a third). Other
  accounts paying u are often in the same pattern.
- Store each graph in a small Neo4j dataset containing the perturbed
  cohort contexts, patterns, and `:Decoy` nodes (3,100–7,700
  transactions). E1, E2, unit, and descriptor queries stay the same.
- For redundancy (5c), rerun G-structure with all items of the first
  explanation excluded. Flag non-uniqueness if the disjoint result
  achieves at least 90% of the first result's improvement over the
  empty explanation, Δ = J(E) − J(∅). The original plan compared
  J(E₂) with J(E₁). Two interchangeable reasons can both have J
  near zero because removing either leaves the other. The improvement
  score handles this case, as verified with a toy scorer.

```bash
uv run --locked python scripts/perturb_structure.py --config configs/iter6b.yaml
uv run --locked python scripts/structure_report.py --part 6b
```

**Context construction.** The target context is the subgraph induced by
accounts within two hops. Adding y→z can introduce z and older
transactions between second-hop accounts. Cypher paths never go through
two second-hop accounts so the queries are unaffected, but explanations
can cite those transactions. Each decoy dataset is therefore built from
the perturbed contexts themselves.

**Measurements.** From `outputs/iter6b/structure.md` and figures
`fid_plus_decoys.png` and `redundancy_decoys.png`. Budget k = 5,
restricted to targets with a possible alternative path.

| Model | Strategy | Fid+ (0 → 100% paths) | Fid+ (100% noise) | Cites a decoy (paths / noise) | Recall (0 → paths / noise) | Jaccard vs. level 0 (paths / noise) |
|---|---|---:|---:|---:|---:|---:|
| M1 | E1 | 1.00 → 0.93 | 1.00 | 0 / 0 | 0.48 → 0.48 / 0.48 | 1.00 / 1.00 |
| M1 | E2 | 0.38 → 0.24 | 0.38 | 74% / 0 | 0.31 → 0.27 / 0.31 | 0.44 / 1.00 |
| M1 | G-structure | 0.97 → 0.89 | 0.96 | 46% / 0 | 0.40 → 0.33 / 0.40 | 0.70 / 0.98 |
| M2 | E1 | −1.26 → −1.32 | −1.23 | 0 / 0 | 0.48 → 0.48 / 0.48 | 1.00 / 1.00 |
| M2 | E2 | −0.29 → −0.17 | −0.31 | 70% / 0 | 0.31 → 0.27 / 0.31 | 0.46 / 1.00 |
| M2 | E3 | −0.62 → −0.69 | −0.28 | 28% / 94% | 0.33 → 0.37 / 0.11 | 0.51 / 0.22 |
| M2 | G-structure | 0.32 → 0.24 | 0.30 | 35% / 50% | 0.10 → 0.09 / 0.09 | 0.61 / 0.52 |
| M2 | G-full | 16.8 → 16.1 | 16.6 | 22% / 11% | 0.01 → 0.01 / 0.01 | 0.81 / 0.87 |

**Milestone J6.** G-structure at k = 5, on targets with a possible path,
using paired 95% confidence intervals.

| Model | Path ΔFid+ | Noise ΔFid+ | Difference | Non-unique (0 → 100% paths) |
|---|---:|---:|---:|---:|
| M1 | −0.077 [−0.136, −0.023] | −0.006 [−0.022, 0.004] | −0.071 [−0.126, −0.023] | 8% → 13% (Δ CI [−0.03, 0.13]) |
| M2 | −0.080 [−0.150, −0.004] | −0.022 [−0.049, 0.005] | −0.058 [−0.118, 0.009] | 2% → 6% (Δ CI [−0.02, 0.11]) |

**Scores and redundancy.** Alternative paths lower scores by 0.03 log-odds
on average. M1 loses six of 82 alerts. Noise raises M2 scores by 0.11
and leaves M1 scores unchanged. In the full cohort without decoys,
13% of G-structure explanations for M1 are non-unique, compared with
0.5% for M2.

**Cost and validation.**

- With path decoys at 100%, E2 takes about three times longer
  (0.016 to 0.049 seconds for 242 targets). Named-unit queries take
  1.8 times as long. Noise leaves Cypher timings unchanged.
- The largest context grows from 613 to 1,879 transactions. Each level
  takes 1.5–2.5 minutes and the full experiment takes 14 minutes.
- At level zero, the small graph reproduces all descriptors from
  the full graph and 2,920 deterministic explanations from iteration 5.
  Cypher correctness agrees with Python on 11,452 explanations.

**Conclusion.**

- J6 holds for M1, with a small effect. Alternative paths reduce
  G-structure necessity by about 0.08 log-odds (8% of Fid+), more than
  noise. The confidence interval for the rise in redundancy from
  8% to 13% includes zero. M2's decrease is significant on its own,
  but its difference from noise is inconclusive.
- E2 includes decoys in 70–74% of cases starting at the 25% level,
  and recall falls from 0.31 to 0.27. G-structure includes them
  in 35–46% of cases, reducing M1 recall from 0.40 to 0.33.
  E1 cannot select the decoys because they avoid u and v.
- With noise, E3 cites a decoy in 94% of cases and recall falls
  from 0.33 to 0.11. Its Jaccard similarity to the original is 0.22,
  while Fid+ rises from −0.62 to −0.28. Measured fidelity increases
  as correctness falls.
- G-full and G* keep the payment format, with Jaccard similarity
  of 0.81–0.99. The shortcut result also reproduces on weekdays
  (R3, R5, R6).
- M2's context lowers suspicion for only 25% of weekday targets
  and raises it for 69%. E1's Fid+ becomes positive (0.12). The denser
  graph has contexts four times as large and excludes 26% of test
  positives under the 1,000-edge cutoff versus 7% on the weekend.
  G-structure J decreases (3.3 to 0.8 for M2, 1.9 to 1.4 for M1),
  consistent with H3, with retrained models in each period.
  E1 still has the highest recall (0.47–0.49).
- Graph structure changes the evidence selected more than its necessity
  (Q3). Decoys enter E2, E3, and G-structure and reduce correctness.
  The same architecture also relies more on context after training on
  a denser graph.
- In the full unperturbed cohort (5c), flagging redundant explanations
  is most relevant for M1 (13% versus M2's 0.5%).
- Alternative paths are possible for about a third of laundering
  cases, where u has an incoming transfer from outside the cohort.
  Decoys are local. The window comparison changes graph density, size,
  and prevalence together.

**Decisions.** Experiment 4 of the paper combines the retrained and frozen
settings, using `outputs/iter6b/figures/fid_plus_decoys.png` and
`redundancy_decoys.png`. Separate size variation and LI-Small remain future work.

---

## Learning an explanation selection rule (November 28, 2026)

**Question.** Can local neighborhood features alone tell us which type of
explanation to use (Topic 5, section 8, Q5)?

**Change.** Use the weekend explanations from iterations 4 and 5 for training
and the weekday results from 6a for transfer. We committed
`configs/iter6c.yaml` before seeing results.

- Use 13 strict descriptors, context size, and three absence flags.
  A test checks that target attributes, score, label, and pattern are
  excluded.
- Train two decision trees per model in `src/xai_aml/guidance.py`,
  with maximum depth three, at least ten targets per leaf, and
  balanced classes. The first predicts whether context raises suspicion,
  defined as a score drop of at least 10⁻⁴ log-odds after removing it.
  When it does, the second chooses the larger fixed-feature J at k = 5
  between E1 and E2, favoring E1 in a tie.
- Evaluate with 25 repetitions of two-fold cross-validation, averaging
  each target's out-of-fold results and computing paired bootstrap
  intervals. For transfer, train on the whole weekend and test on
  weekdays.
- The 10⁻⁴ tolerance is a change from the original plan. M2 evaluates
  contexts in batches, with differences up to 3 × 10⁻⁶ for a repeated
  context. Without tolerance, 8% looked incriminating, even for some
  empty contexts.

```bash
uv run --locked python scripts/guidance_rule.py --config configs/iter6c.yaml
```

**Measurements.** From `outputs/iter6c/guidance.md`.

| Window | Model | Context raises suspicion | Q1: balanced accuracy | E2 better | Q2: rule J − always E1 | Rule recall − E1 |
|---|---|---:|---:|---:|---:|---:|
| Weekend | M2 | 3% | No fit (5 targets) | — | — | — |
| Weekend | M1 | 61% | 0.69 [0.65, 0.73] | 17% | **−0.28** [−0.50, −0.09] | −0.12 [−0.18, −0.06] |
| Weekdays | M2 | 69% | 0.68 [0.63, 0.72] | 55% | +0.35 [0.21, 0.51] | −0.19 [−0.28, −0.09] |
| Weekdays | M1 | 79% | 0.77 [0.71, 0.81] | 47% | +0.29 [0.15, 0.43] | −0.19 [−0.29, −0.10] |
| Weekend → weekdays transfer | M1 | — | 0.68 [0.61, 0.75] | — | +0.01 [−0.12, 0.14] | — |

For weekend M1, on targets where context raises suspicion:

| Strategy | Fixed-feature J |
| --- | ---: |
| Selection rule | 0.88 |
| Always E1 | 1.16 |
| Oracle (better of E1 and E2) | 1.36 |
| G-structure (11 ms per target) | 1.51 |

The tree predicts in 13 µs. Its rules give an interpretable answer to
section 8 of the assignment.

- **Weekend M1.** Show transactions when the context has at least two
  and u→v is new. Choose paths (E2) if an upstream chain to u exists
  and the context is small (≤ 16) or the sender has been active within
  two hours. Otherwise, choose neighbors (E1).
- **Weekday M1.** Show transactions when the sender has been inactive for
  over four hours or the recipient for over eight hours. Choose paths
  if u has received earlier payments, and the context exceeds 26
  transactions or u has sent several earlier payments. Otherwise,
  choose neighbors.
- Context that raises suspicion has only a weak association with
  neighbor correctness. For weekend M1, E1 recall is 0.53 when context
  raises suspicion and 0.48 otherwise (only 11 cases in the latter
  group). On weekdays, it is 0.50 and 0.29.

**Conclusion.**

- The rule falls short of its predefined weekend criterion. The first
  tree predicts well (0.69 with confidence interval above 0.5). E2 is
  better in only 17% of cases, and the balanced tree selects it too
  often. Always selecting E1 works better on the weekend.
- On weekdays the rule beats E1 by 0.29–0.35 log-odds for both models.
  E2 is better about half the time, so the choice depends on the
  graph and model.
- The first tree transfers across windows (balanced accuracy 0.68).
  The second's gain is +0.01 and its confidence interval contains zero.
- Selecting by fidelity costs 0.12–0.19 recall against E1. When paths
  give higher fidelity, they can lead away from the actual pattern.
- A tree can predict whether context raises suspicion without a model
  call (0.68–0.77 balanced accuracy). Measuring the effect directly
  requires one model call. Choosing between neighbors and paths works
  only locally and costs correctness.
- For an analyst, show decisive features (G*), add recent neighbors
  (E1) when context raises suspicion, and mark an explanation
  non-unique when an alternative exists.

**Decisions.** Freeze experiments 4 (structure) and 5 (selection).
Draft the related work, protocol, and results for experiments 1–5.

---

## Testing the robustness of the conclusions (November 28, 2026)

**Question.** Do the conclusions of iterations 4–6 survive robust fidelity,
different model seeds, and fresh decoy draws? The original plan anticipated
robust fidelity to address perturbations outside the training distribution.

**Change.** Keep the data and strategies fixed. Commit the three protocols
in `configs/iter7.yaml`, `iter7c_s43.yaml`, and `iter7c_s44.yaml` in advance.

- **7a, robust fidelity.** Apply Zheng et al.'s method (ICLR 2024) to
  the iteration 5 explanations at k = 5 and to G*. For robust Fid+,
  undo each item with probability α₁ = 0.1. For robust Fid−, keep
  each other transaction with probability α₂ = 0.9 and, in the full
  variant, replace each omitted feature group with probability 0.1.
  Use the paper's settings and 50 draws. Apply the same perturbation
  procedure to a randomized baseline of the same composition. A test checks that α₁ = 1 and α₂ = 0 exactly recover
  classical fidelity.
- **7b, model seeds.** Rerun iteration 5 explanations with M2 seeds
  42 and 44 and M1 seeds 43 and 44, from iteration 3.
- **7c, decoy seeds.** Repeat the 100% decoy condition with seeds
  43 and 44.
- **Predefined conclusions.** On laundering cases with more than
  five context transactions, C1 says format is most faithful (H4),
  C2 says E1 is faithful to M1 (J4), C3 says M2 context lowers suspicion,
  C4 is J5, C5 says guided explanations are less correct than E1,
  and C6 is J6 (H3).

```bash
uv run --locked python scripts/robust_fidelity.py --config configs/iter7.yaml     # 7a
uv run --locked python scripts/explain_seeds.py --config configs/iter7.yaml       # 7b
for s in 43 44; do
  uv run --locked python scripts/perturb_structure.py --config configs/iter7c_s$s.yaml  # 7c
done
uv run --locked python scripts/robustness_report.py --config configs/iter7.yaml
```

**Measurements.** From `outputs/iter7/robustness.md` and
`outputs/iter7/figures/robust_vs_classic.png`.

### 7a. Robust fidelity at k = 5 (log-odds)

| Model | Strategy | Classical Fid+ | Robust Fid+ | Classical full J | Robust full J | Robust control |
|---|---|---:|---:|---:|---:|---:|
| M2 | E1 | −1.52 | −0.147 | −12.1 | −1.07 | −0.98 |
| M2 | G-structure | 0.27 | 0.028 | −8.8 | −0.83 | −0.94 |
| M2 | E5 | 11.1 | 1.08 | 14.1 | 1.35 | 1.37 |
| M2 | E1+E5 | 7.2 | 0.80 | 6.7 | 0.70 | −0.57 |
| M2 | G-full | 16.7 | 1.56 | 19.2 | 1.89 | 0.78 |
| M1 | E1 | 0.58 | **−0.014** | −8.5 | −0.94 | −0.86 |
| M1 | G-structure | 0.77 | 0.023 | −7.8 | −0.84 | −0.93 |
| M1 | E5 | 9.0 | 0.95 | 8.2 | 0.97 | 0.95 |
| M1 | G-full | 11.3 | 1.53 | 12.5 | 1.63 | 0.66 |

- Rankings are similar under robust fidelity. Spearman correlations
  for full J are 0.97 (M2) and 0.93 (M1). For fixed-feature J on
  structural strategies alone, they are 1.00 and 0.80.
- C1 and C3 hold. C4 (J5) holds with +1.18 [1.00, 1.39] for M2 and
  +1.02 [0.89, 1.15] for M1.
- C2 fails. M1's E1 has robust Fid+ near zero, and its difference
  from random is −0.008 [−0.029, 0.013].

### 7b. Model seeds (classical fidelity)

| Conclusion | Seeds 43 / 42 (iteration 5) | Seeds 42 / 43 | Seeds 44 / 44 |
|---|---|---|---|
| C1, C3, C4, C5 (M2 and M1) | yes | yes | yes |
| C2: E1 − control, M1 | +0.63 [0.41, 0.87] | +0.08 [−0.15, 0.31] | **−0.34** [−0.53, −0.14] |

| Metric (mean ± SD across three seeds) | M2 | M1 |
|---|---:|---:|
| J5 (G-full − E1+E5) | 13.8 ± 1.4 | 5.9 ± 0.8 |
| E1 / G-full recall | 0.49 / 0.01 ± 0.01 | 0.49 / 0.15 ± 0.07 |
| G* share citing format | 0.98 ± 0.02 | 0.99 ± 0.00 |
| G-structure − E1 (Fixed-feature J) | 2.0 ± 1.3 | 1.5 ± 0.5 |
| Share of targets where context lowers suspicion | 0.69 ± 0.22 | 0.42 ± 0.17 |

E1 recall is independent of the model seed because E1 is model-independent.

### 7c. Decoy draws (G-structure, k = 5, targets with a possible path)

| Draw | Path ΔFid+, M1 | Difference from noise, M1 | J6 (M1 / M2) |
|---|---:|---:|---|
| 42 (6b) | −0.077 [−0.136, −0.023] | −0.071 [−0.126, −0.023] | yes / no |
| 43 | −0.077 [−0.135, −0.023] | −0.071 [−0.125, −0.023] | yes / no |
| 44 | −0.075 [−0.134, −0.022] | −0.069 [−0.123, −0.021] | yes / no |
| Combined | −0.076 [−0.131, −0.017] | −0.070 [−0.121, −0.026] | yes / no |

- M2's necessity decreases under path decoys on each draw (intervals
  below zero). The difference from noise is inconclusive on every draw.
- Redundancy increases by 0.02–0.07 in each draw, with intervals
  touching or spanning zero.

**Cost and validation.** 7a takes two minutes and 20 seconds for 3,248
explanations and 301 perturbed inputs per explanation. 7b takes five
minutes and 7c takes 12. Recomputed classical fidelity matches iteration
5 on all 3,248 explanations. Level zero of every decoy draw reproduces
iteration 5. Cypher and Python correctness agree on 3,272 explanations
in 7b and 9,816 in 7c.

**Conclusion.**

- J7 holds by its predefined rule, with no more than one failed
  conclusion per variant and largely preserved rankings. The same
  conclusion fails in every check.
- C2 depends on seed and measurement. E1 is faithful to M1 for seed
  42, inconclusive for seed 43, and less faithful than random for
  seed 44. Its effect disappears under robust fidelity. Removing
  five recent neighbors at once abruptly changes recency and absence
  features, likely taking the input out of distribution. J4 is
  therefore tentative. E1 still has the best correctness (C5).
- The format shortcut (C1), guided fidelity gain (C4), and low
  correctness of guided explanations (C5) hold across the robust
  fidelity and seed checks. The shortcut result survives changing
  the metric.
- C3 holds on average, with M2 context lowering suspicion in 44–84%
  of targets depending on the seed.
- For M1, J6 (H3) holds across decoy draws with a small effect
  (−0.08 log-odds). For M2 it is inconclusive on every draw.
- Structural strategy differences vary by seed. The G-structure
  advantage over E1 ranges from 0.9 to 3.5 for M2. Report this
  dispersion alongside the mean.

**Decisions.** Freeze these results. Describe C2 as tentative in the
paper and present robust fidelity and seed dispersion for the remaining
conclusions. Use `outputs/iter7/figures/robust_vs_classic.png`.
