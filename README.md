# Explainable Anti-Money-Laundering Alerts with Neo4j

Which parts of a transaction graph explain why a model flagged a payment, and do
those explanations recover the actual laundering pattern? We compare Cypher
rules, gradient boosting, and a graph neural network on IBM's synthetic
AMLworld data. Neo4j stores the transactions, ground-truth patterns, and model
explanations so they can be queried together.

NoSQL Database Systems project, Master's in IASD (Year 2), Université Paris
Dauphine-PSL. Corentin Juste, Bogdan Gorelov, Felix Charotte, and Solal Berrebi.

## Paper and demonstrations

| Resource | What it covers |
| --- | --- |
| [English paper](article-en.pdf) · [LaTeX source](docs/article-en.tex) | Full study, experimental protocol, results, and limitations |
| [French paper](article.pdf) · [LaTeX source](docs/article.tex) | Original French edition |
| [Final demonstration](notebooks/02_final_demo.ipynb) | Neo4j, rule and boosting models, explanations, correctness, and decoys |
| [Prototype walkthrough](notebooks/01_walkthrough.ipynb) | Follow one transaction from IBM data to a PGExplainer mask |
| [Research journal](docs/journal.md) | Questions, decisions, measurements, and commands for each iteration |
| [Course assignment](docs/assignment.md) | English translation of the project brief and general instructions |

## Main findings

**Fidelity** measures how well an explanation reflects the model's reasoning.
**Correctness** measures how well it recovers the visible part of the actual
laundering pattern, using AMLworld's ground truth.

- The most faithful explanations cite the ACH payment format, present in 91%
  of laundering transactions and 14% of legitimate traffic. They recover
  almost none of the laundering pattern.
- Recent transfers involving the two target accounts (E1) recover the most
  of the pattern among transaction-based explanations, with 0.49 recall
  and a Cypher query time under 0.2 ms. Their fidelity is sensitive to
  the evaluation protocol.
- Guided search improves fidelity in under 0.2 seconds at a cost in
  correctness. Three to five items capture most of the gain.
- False paths have a small effect on explanation necessity. They are often
  selected as evidence, reducing correctness.

Weekend test results use 67,102 transactions, including 143 laundering
transactions. AP is average precision. The learned models report mean AP
and standard deviation across three seeds.

| Model | AP | F1 at validation threshold |
| --- | ---: | ---: |
| Random | 0.002 | 0.005 |
| M0, Cypher rules | 0.029 | 0.136 |
| M1, gradient boosting with graph features | 0.111 ± 0.058 | 0.155 |
| M2, Multi-GIN | 0.075 ± 0.018 | 0.133 |

See the [study design](docs/methods.md) for the graph schema, temporal protocol,
explanation strategies, and hypothesis results.

## Quick start

Install `uv` and Docker with Compose. The pinned CPU environment uses Python
3.12 and needs about 2 GB of disk space. The HI-Small CSV is about 476 MB.

```bash
uv sync --locked --python 3.12
cp .env.example .env
# Set NEO4J_PASSWORD in .env before starting Neo4j.
docker compose up -d
docker compose ps   # Wait for the service to become healthy.
uv run --locked python scripts/download_ibm.py
```

Neo4j Browser is at <http://localhost:7475>. Connect over Bolt at
`bolt://localhost:7688` with username `neo4j` and the password from `.env`.

- [Reproduce the experiments, run tests, or build the papers](docs/reproduce.md)
- [Explore transactions, explanations, and decoys in Neo4j](docs/neo4j.md)

## Repository layout

| Path | Contents |
| --- | --- |
| [configs/](configs/) | YAML configurations for the prototype and each experiment |
| [scripts/](scripts/) | Data preparation, training, explanation, and report commands |
| [src/xai_aml/](src/xai_aml/) | Graph storage, models, explainers, and evaluation |
| [notebooks/](notebooks/) | Walkthrough and final demonstration |
| [tests/](tests/) | Unit tests and Neo4j integration tests |
| [docs/](docs/) | Paper sources, figures, study guides, and research journal |
| [vendor/multi_gnn/](vendor/multi_gnn/UPSTREAM.md) | IBM Multi-GNN provenance and Apache 2.0 license |

Data, generated results, and local credentials live in `data/`, `outputs/`,
and `.env`. Git ignores them.

## Limitations and AI use

The study uses one synthetic dataset and two 48-hour periods. Its windows
truncate patterns and omit prior history, and some comparisons use small
cohorts. Density, size, and fraud prevalence vary together between the two
periods. The [English paper](article-en.pdf) details these limits and the
experiments left open.

Generative AI tools assisted with literature review, development, and writing.
The group ran the experiments manually and checked the results. The evaluated
models and explanation strategies run without generative AI. See the paper's
Declaration of AI Use for details.
