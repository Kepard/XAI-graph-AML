# IBM Multi-GNN provenance

- Upstream [IBM/Multi-GNN](https://github.com/IBM/Multi-GNN)
- Pinned commit `252b0252afca109d1d216c411c59ff70753b25fc` (February 13, 2024)
- Apache 2.0 [license](LICENSE)
- `models.py` and `data_util.py` are unmodified upstream copies.

The prototype uses `GINe`, `GraphData.add_ports()`, and IBM's
`to_hetero(..., aggr="mean")` conversion for reverse message passing.
The project provides its own training pipeline and excludes upstream
Weights & Biases orchestration.

## Project adaptations

- Load data through Neo4j and retain transaction identifiers for traceability.
- One-hot encode categories, apply `log1p` to amounts and ports, and fit
  normalization on the training data.
- Build exact two-hop contexts as disjoint graphs per transaction,
  with separate ego markers.
- Copy reverse attributes before swapping ports so the reverse and
  original attributes do not alias.
- Capture embeddings before the classifier with a hook.
- Apply the same explanation mask to the forward and reverse messages of
  a transaction.
- With `data.temporal: strict`, recalculate ports using `strict_ports`.
  Ports still represent the order in which neighbors first appear.
  Neighbors first seen in the same minute share a port, and only earlier
  minutes count. The unstable sort in `add_ports()` orders ties
  arbitrarily, and adding later transactions can change that order.
  The retrospective protocol uses `add_ports()` directly.

All adaptations are in [src/xai_aml](../../src/xai_aml/). The PGExplainer
adapter reuses PyTorch Geometric 2.6.1's MLP, Concrete relaxation,
temperature, loss, and regularizers. Its loop targets a transaction and
handles Multi-GIN's heterogeneous message passing.
