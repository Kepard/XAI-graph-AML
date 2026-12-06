import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from xai_aml.common import load_config, seed_everything


@pytest.fixture
def config():
    cfg = load_config()
    cfg["model"]["hidden_dim"] = 8
    cfg["model"]["layers"] = 2
    seed_everything(42)
    return cfg


@pytest.fixture
def context():
    # Two 0→1 transfers, a connected neighbor, and an account two hops away.
    return Data(
        x=torch.tensor([[1., 1.], [1., 1.], [1., 0.], [1., 0.]]),
        edge_index=torch.tensor([[0, 0, 1, 2, 3], [1, 1, 2, 3, 1]]),
        edge_attr=torch.tensor([[0., 1., 0., 0., 1., 0.],
                                [0., 4., 0., 0., 0., 1.],
                                [1., 2., 1., 1., 1., 0.],
                                [2., 0., 0., 1., 1., 0.],
                                [3., 1., 2., 0., 0., 1.]]),
        y=torch.tensor([1, 0, 0, 1, 0]), target_pos=torch.tensor([0]),
    )


@pytest.fixture
def transactions():
    rows = []
    for i, split in enumerate(["train", "train", "validation", "test"]):
        u, v = ("A", "B") if i < 2 else ("B", "C")
        rows.append({"tx_id": f"fixture:{i}", "source_row": i,
                     "source": "1:" + u, "target": "1:" + v,
                     "from_bank": "1", "from_account": u, "to_bank": "1", "to_account": v,
                     "timestamp": 1662000000 + i * 3600, "amount_received": 10. + i,
                     "amount_paid": 10. + i, "receiving_currency": "USD" if i < 3 else "EUR",
                     "payment_currency": "USD", "payment_format": "ACH",
                     "label": i % 2, "split": split})
    return pd.DataFrame(rows)


# (sender, recipient, minute). Target t2 (C→A, minute 4) closes A→B→C.
# t3 shares the minute, t4 is an earlier parallel transfer, and t5 is later.
CYCLE_EDGES = [("A", "B", 0), ("B", "C", 2), ("C", "A", 4), ("C", "A", 4), ("C", "A", 1),
               ("A", "B", 6), ("D", "C", 0), ("B", "D", 3)]


@pytest.fixture
def cycle_frame():
    from xai_aml.data import CANONICAL

    def build(dataset_id):
        rows = [{"tx_id": f"{dataset_id}:{i}", "source_row": i, "source": "1:" + u,
                 "target": "1:" + v, "from_bank": "1", "from_account": u, "to_bank": "1",
                 "to_account": v, "timestamp": 1_662_000_000 + 60 * minute,
                 "amount_received": 10.0, "amount_paid": 10.0, "receiving_currency": "USD",
                 "payment_currency": "USD", "payment_format": "ACH", "label": 0,
                 "split": "train"} for i, (u, v, minute) in enumerate(CYCLE_EDGES)]
        return pd.DataFrame(rows)[CANONICAL]
    return build
