import numpy as np
import pandas as pd
import pytest

from xai_aml.data import CANONICAL, build_graphs, build_test_graph
from xai_aml.decoys import count_at, is_decoy, make_decoys, perturbed_frame, select
from xai_aml.descriptors import frame_descriptors

# (sender, recipient, minute, split). Target U→V at minute 100 has two transfers
# into U (Y→U and B→U) and one from V (V→A), allowing chains and cycles.
EDGES = [("W1", "W2", 0, "train"), ("W2", "W3", 5, "train"), ("V", "A", 20, "train"),
         ("Y", "U", 50, "train"), ("B", "U", 60, "validation"), ("W3", "W4", 70, "validation"),
         ("W4", "W5", 80, "test"), ("U", "V", 100, "test")]
TARGET = "f:7"


@pytest.fixture
def frame():
    rows = [{"tx_id": f"f:{i}", "source_row": i, "source": "1:" + u, "target": "1:" + v,
             "from_bank": "1", "from_account": u, "to_bank": "1", "to_account": v,
             "timestamp": 1_662_000_000 + 60 * minute, "amount_received": 10.0 + i,
             "amount_paid": 10.0 + i, "receiving_currency": "USD", "payment_currency": "USD",
             "payment_format": "ACH", "label": 0, "split": split}
            for i, (u, v, minute, split) in enumerate(EDGES)]
    return pd.DataFrame(rows)[CANONICAL]


def descriptors(df, tx="f:7"):
    position = df.tx_id.tolist().index(tx)
    return frame_descriptors(df.source, df.target, df.timestamp, position)


def build(frame, kind, size=6, seed=0):
    return make_decoys(frame, [TARGET], {TARGET: size}, kind, 1.0, 3600,
                       np.random.default_rng(seed))


@pytest.mark.parametrize("kind", ["chemins", "bruit"])
def test_decoys_spare_the_target_and_stay_in_its_past(frame, kind):
    for seed in range(20):
        decoys, possible = build(frame, kind, seed=seed)
        assert len(decoys) == 6 and all(possible[TARGET].values())
        assert not ({"1:U", "1:V"} & (set(decoys.source) | set(decoys.target)))
        assert (decoys.timestamp < 1_662_000_000 + 6000).all()
        assert (decoys.timestamp % 60 == 0).all() and (decoys.label == 0).all()
        assert decoys.tx_id.map(is_decoy).all() and (decoys.source_row < 0).all()
        assert (decoys.from_bank + ":" + decoys.from_account == decoys.source).all()
        # Nested decoy levels.
        half, full = select(decoys, 0.5, {TARGET: 6}), select(decoys, 1.0, {TARGET: 6})
        assert len(half) == count_at(0.5, 6) == 3 and set(half.tx_id) <= set(full.tx_id)
        assert select(decoys, 0, {TARGET: 6}).empty


def test_each_path_decoy_adds_one_path_and_noise_adds_none(frame):
    reference = descriptors(frame)
    decoys, _ = build(frame, "chemins", seed=3)
    assert set(decoys.decoy_type) == {"chaîne amont", "cycle"}
    before = reference
    for i in range(len(decoys)):
        after = descriptors(perturbed_frame(frame, decoys.iloc[:i + 1]))
        assert after["upstream_paths_2"] == before["upstream_paths_2"] + 1
        if decoys.decoy_type.iloc[i] == "cycle":
            assert after["cycles_len4"] == before["cycles_len4"] + 1
        for name in ("src_out", "src_in", "dst_in", "dst_out", "parallel", "src_since_last",
                     "dst_since_last"):
            assert after[name] == reference[name]
        before = after
    noise, _ = build(frame, "bruit", seed=3)
    assert descriptors(perturbed_frame(frame, noise)) == reference


def test_no_decoy_without_structure(frame):
    alone = frame[frame.tx_id.isin(["f:0", "f:1", "f:5", "f:6", "f:7"])].reset_index(drop=True)
    decoys, possible = build(alone, "chemins")
    assert decoys.empty and possible[TARGET] == {"chaîne amont": False, "cycle": False}
    noise, possible = build(alone, "bruit")
    assert noise.empty and possible[TARGET] == {"bruit": False}


def test_perturbed_graph_keeps_original_indices(frame):
    graphs, encoder = build_graphs(frame, "strict")
    decoys, _ = build(frame, "chemins")
    graph = build_test_graph(perturbed_frame(frame, decoys), encoder, "strict")
    n = len(frame)
    assert graph.tx_ids[:n] == graphs["test"].tx_ids
    assert graph.edge_index.shape[1] == n + len(decoys)
    # The target keeps its features and ports.
    target = graphs["test"].tx_ids.index(TARGET)
    assert (graph.edge_attr[target] == graphs["test"].edge_attr[target]).all()
