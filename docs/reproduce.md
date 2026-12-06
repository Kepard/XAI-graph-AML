# Reproduce the experiments

Follow the [quick start](../README.md#quick-start) to install the pinned CPU
environment and start Neo4j 5.26 Community. `download_ibm.py` downloads the
[HI-Small transactions and patterns](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
to `data/raw/`, records each SHA-256, and reuses a verified local copy.

Run the commands below from the repository root in order. Each step reads its
configuration from `configs/` and writes to `outputs/`. Later steps reuse
earlier results. Timings are approximate for an Apple Silicon CPU. Multi-GIN is
repeatable on a given machine, and results can vary across platforms. The main
explanation configs use the models with the best validation AP, M2 seed 43
and M1 seed 42.

## 1. Prepare strict weekend data

```bash
uv run --locked python scripts/prepare.py --config configs/iter2.yaml       # About 90 seconds
uv run --locked python scripts/descriptors.py --config configs/iter2.yaml   # Descriptor study
```

`prepare.py` reads the full dataset to select the window, imports and verifies
it in Neo4j, checks the round trip, and exports PyTorch Geometric graphs.

## 2. Compare the three predictors

```bash
uv run --locked python scripts/features.py --config configs/iter3.yaml     # Descriptors, about 9 minutes
uv run --locked python scripts/rules.py --config configs/iter3.yaml        # M0
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml    # M1
for seed in 42 43 44; do
  uv run --locked python scripts/train.py --config configs/iter3.yaml --seed "$seed"
done
uv run --locked python scripts/compare_models.py --config configs/iter3.yaml
```

Each M2 run takes about seven minutes. The selected M0 rule is exported to
`outputs/iter3/m0/rules/rules.cypher` with parameters `$ids`, `$dataset`,
and `$cap`.

## 3. Evaluate the baseline explanations

```bash
uv run --locked python scripts/explain_strategies.py --config configs/iter4.yaml
uv run --locked python scripts/explanation_report.py --config configs/iter4.yaml
```

E0, E1, E2, E3, and E5 explain the 143 eligible laundering transactions and
50 false alerts per model. The script checks agreement between Cypher and
Python selections, descriptors, and correctness scores. It also checks that
the identity mask reproduces the stored scores. Neo4j records have `run: 'iter4'`.

## 4. Evaluate guided explanations at different budgets

```bash
uv run --locked python scripts/explain_budget.py --config configs/iter5.yaml
uv run --locked python scripts/budget_report.py --config configs/iter5.yaml
```

Budgets are 1, 3, 5, 10, and 20 items. The
[guided search](../src/xai_aml/explainers/guided.py) selects transactions and
[named groups](../src/xai_aml/explainers/units.py), with features and
absences added in G-full. At `k = 5` the script checks that E1, E2, and E3
reproduce the previous step's fidelity. It stores the `k = 5` and G\*
explanations in Neo4j with `run: 'iter5'`.

## 5. Study graph structure and the selection rule

### 6a. Retrain on the weekday window

Allow about two hours for the full weekday pipeline. The explanations use the
models with the best validation AP (`select: best_validation_ap`).

```bash
uv run --locked python scripts/prepare.py --config configs/iter6a.yaml
uv run --locked python scripts/features.py --config configs/iter6a.yaml
uv run --locked python scripts/rules.py --config configs/iter6a.yaml
uv run --locked python scripts/train_gbm.py --config configs/iter6a.yaml
for seed in 42 43 44; do
  uv run --locked python scripts/train.py --config configs/iter6a.yaml --seed "$seed"
done
uv run --locked python scripts/compare_models.py --config configs/iter6a.yaml
uv run --locked python scripts/explain_budget.py --config configs/iter6a.yaml
uv run --locked python scripts/budget_report.py --config configs/iter6a.yaml
uv run --locked python scripts/structure_report.py --part 6a
```

### 6b. Add local decoys with the models frozen

Allow about 15 minutes. `perturb_structure.py` adds alternative paths or
matched noise around each target while leaving its accounts untouched. Each
condition has a Neo4j dataset ID of the form `<dataset>-6b-<kind>-<level>`
with decoy transactions labeled `:Decoy`. It also measures whether multiple
explanations attain comparable fidelity.

```bash
uv run --locked python scripts/perturb_structure.py --config configs/iter6b.yaml
uv run --locked python scripts/structure_report.py --part 6b
```

### 6c. Learn a selection rule

Run this after the baseline and guided explanations and the weekday pipeline.
[Two decision trees](../src/xai_aml/guidance.py) of depth at most three decide
whether to show transactions and whether to select recent neighbors or paths.

```bash
uv run --locked python scripts/guidance_rule.py --config configs/iter6c.yaml
```

## 6. Check robustness

```bash
uv run --locked python scripts/robust_fidelity.py --config configs/iter7.yaml  # 7a, about 3 minutes
uv run --locked python scripts/explain_seeds.py --config configs/iter7.yaml    # 7b, about 5 minutes
for seed in 43 44; do
  uv run --locked python scripts/perturb_structure.py --config "configs/iter7c_s${seed}.yaml"
done
uv run --locked python scripts/robustness_report.py --config configs/iter7.yaml
```

7a measures robust fidelity with α₁ = 0.1, α₂ = 0.9, and 50 draws. 7b reruns
the explanations with other model seeds. 7c adds two new decoy draws.
`robustness_report.py` evaluates conclusions C1–C6 and writes
`outputs/iter7/robustness.md`.

## Preliminary studies and notebooks

| Configuration | Purpose | Script |
| --- | --- | --- |
| `configs/window_study.yaml` | Compare six windows without training | `window_study.py` |
| `configs/iter1.yaml` | Prepare the selected window and attach ground truth | `prepare.py` |
| `configs/context_study.yaml` | Measure how temporal rules affect contexts | `window_study.py` |
| `configs/prototype.yaml` | Three-hour prototype with retrospective context | `prepare.py`, `train.py`, `explain.py` |
| `configs/prototype_causal.yaml` | Three-hour prototype with strict context | `prepare.py`, `train.py`, `explain.py` |

The prototype has only two eligible test positives and illustrates the
pipeline. To generate its notebook inputs, run:

```bash
uv run --locked python scripts/prepare.py --config configs/prototype.yaml
uv run --locked python scripts/train.py --config configs/prototype.yaml
uv run --locked python scripts/explain.py --config configs/prototype.yaml
uv run --locked python scripts/explain.py --config configs/prototype.yaml --seed 43
uv run --locked python scripts/compare_explanations.py
```

Open the [prototype walkthrough](../notebooks/01_walkthrough.ipynb) with the
Python kernel from `.venv` and run the cells in order. It loads saved artifacts.
The [final demonstration](../notebooks/02_final_demo.ipynb) uses the strict weekend window. It loads the saved M1 model when available,
can fit it for the demo, and falls back to the paper’s reported values when
experiment aggregates are absent.

## Tests

```bash
uv run --locked pytest -q
uv run --locked ruff check src scripts tests
```

The suite has 77 tests covering temporal leakage, Cypher/Python agreement,
and regressions. The integration tests require Neo4j and clean up their own
temporary data. To run the tests independent of Neo4j, use
`uv run --locked pytest -q -m "not integration"`.

## Build the papers

Install Tectonic. Both papers can be built from their committed figures,
without running any experiments.

```bash
cd docs
tectonic -X compile article-en.tex --outdir ..
tectonic -X compile article.tex --outdir ..
```

The PDFs are [article-en.pdf](../article-en.pdf) (English) and
[article.pdf](../article.pdf) (French). Each source uses the figures for its own
language.

To regenerate the figures from the JSON aggregates of iterations 5, 6b,
and 7, run these from the root after reproducing the experiments:

```bash
uv run --locked python scripts/paper_figures.py --language en  # docs/figures/en/
uv run --locked python scripts/paper_figures.py --language fr  # docs/figures/
```
