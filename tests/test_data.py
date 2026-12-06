import pandas as pd
import torch

from xai_aml.data import (ContextIndex, build_graphs, build_test_graph, collate_contexts,
                          validate_frame)


def test_parallel_transactions_are_distinct(transactions):
    graphs, _ = build_graphs(transactions)
    graph = graphs["train"]
    assert graph.num_edges == 2
    assert torch.equal(graph.edge_index[:, 0], graph.edge_index[:, 1])
    assert graph.tx_ids[0] != graph.tx_ids[1]
    assert not torch.equal(graph.edge_attr[0], graph.edge_attr[1])


def test_future_transactions_do_not_change_training(transactions):
    before, encoder_before = build_graphs(transactions)
    changed = transactions.copy()
    changed.loc[changed.split == "test", "amount_received"] = 1e12
    changed.loc[changed.split == "test", "receiving_currency"] = "NEVER_SEEN"
    after, encoder_after = build_graphs(changed)
    assert encoder_before == encoder_after
    assert torch.equal(before["train"].edge_attr, after["train"].edge_attr)
    assert max(before["train"].timestamps) < min(transactions.query("split != 'train'").timestamp)


def test_labels_and_ids_are_not_features(transactions):
    before, _ = build_graphs(transactions)
    changed = transactions.copy()
    changed["label"] = 1 - changed.label
    changed["tx_id"] = "new:" + changed.source_row.astype(str)
    after, _ = build_graphs(changed)
    for split in before:
        assert torch.equal(before[split].x, after[split].x)
        assert torch.equal(before[split].edge_attr, after[split].edge_attr)


def test_context_and_batch_target_alignment(transactions):
    graphs, _ = build_graphs(transactions)
    index = ContextIndex(graphs["test"], hops=2, max_edges=20)
    a, b = index.context(0), index.context(1)
    assert a is not None and b is not None
    batch, targets = collate_contexts([a, b])
    assert torch.equal(batch.y[targets], torch.tensor([0, 1]))
    assert torch.equal(batch.edge_attr[targets[1]], b.edge_attr[int(b.target_pos)])
    assert ContextIndex(graphs["test"], 2, 1).context(0) is None


def test_duplicate_ids_rejected(transactions):
    import pytest
    with pytest.raises(ValueError, match="duplicate IDs"):
        validate_frame(pd.concat([transactions, transactions.iloc[:1]], ignore_index=True))


def test_frozen_encoder_rebuilds_the_test_graph(transactions):
    for temporal in ("strict", "retrospective"):
        graphs, encoder = build_graphs(transactions, temporal)
        rebuilt = build_test_graph(transactions, encoder, temporal)
        expected = graphs["test"]
        for key in ("x", "edge_index", "edge_attr", "y", "timestamps", "target_indices"):
            assert torch.equal(rebuilt[key], expected[key]), key
        assert rebuilt.tx_ids == expected.tx_ids and rebuilt.account_ids == expected.account_ids
    # A new transaction uses the training normalization without refitting the encoder.
    extra = transactions.iloc[[3]].assign(tx_id="fixture:extra", amount_received=1e6)
    rebuilt = build_test_graph(pd.concat([transactions, extra]), encoder, "strict")
    assert torch.equal(rebuilt.edge_attr[:4, 1], graphs["test"].edge_attr[:, 1])
