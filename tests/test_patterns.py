import pandas as pd
import pytest
import torch

from xai_aml.data import CANONICAL, ContextIndex, build_graphs
from xai_aml.patterns import match_patterns, parse_patterns, pattern_records, pattern_summary

# Rows 1 and 3 of the transactions fixture are positive. One row is absent.
TEXT = """BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 2-degree Fan-Out
2022/09/01 03:40,1,A,1,B,11.00,USD,11.00,USD,ACH,1
2022/09/01 05:40,1,B,1,C,13.00,EUR,13.00,USD,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops
2022/09/01 05:40,1,C,1,A,99.00,USD,99.00,USD,ACH,1
END LAUNDERING ATTEMPT - CYCLE
"""
START, END = pd.Timestamp("2022-09-01 00:00"), pd.Timestamp("2022-09-02 00:00")


def test_parse_attempts_and_lines():
    lines, attempts = parse_patterns(TEXT)
    assert attempts.pattern_type.tolist() == ["FAN-OUT", "CYCLE"]
    assert attempts.pattern_detail.tolist() == ["Max 2-degree Fan-Out", "Max 3 hops"]
    assert lines.groupby("attempt").size().tolist() == [2, 1]
    assert lines.timestamp.iloc[0] == 1662000000 + 3600
    assert lines.amount_paid.iloc[1] == 13.0


@pytest.mark.parametrize("broken", [
    TEXT.replace("END LAUNDERING ATTEMPT - CYCLE\n", ""),
    TEXT.replace("END LAUNDERING ATTEMPT - FAN-OUT", "END LAUNDERING ATTEMPT - CYCLE"),
    TEXT.replace(",ACH,1\n2022", ",ACH\n2022", 1),
    TEXT.replace("FAN-OUT:", "UNKNOWN:", 1),
], ids=["missing-end", "mismatched-end", "missing-column", "unknown-pattern"])
def test_malformed_patterns_rejected(broken):
    with pytest.raises(ValueError):
        parse_patterns(broken)


def test_match_rate_and_unclassified_positives(transactions):
    lines, attempts = parse_patterns(TEXT)
    matches, report = match_patterns(lines, transactions, START, END)
    assert matches.tx_id.tolist() == ["fixture:1", "fixture:3"]
    assert (report["matched"], report["unmatched"], report["ambiguous"]) == (2, 1, 0)
    assert report["match_rate"] == pytest.approx(2 / 3)
    assert report["matched_with_label_0"] == 0
    assert report["positives_unclassified"] == 0
    summary = pattern_summary(transactions, matches, attempts)
    assert summary["train"]["by_type"]["FAN-OUT"] == 1
    assert summary["test"]["by_type"]["FAN-OUT"] == 1
    records = pattern_records(matches, lines, attempts, "dataset", "f" * 64)
    assert len(records) == 1 and records[0]["tx_ids"] == ["fixture:1", "fixture:3"]
    assert records[0]["complete"]


def test_window_bounds_and_ambiguous_duplicates(transactions):
    lines, _ = parse_patterns(TEXT)
    _, report = match_patterns(lines, transactions, START, pd.Timestamp("2022-09-01 04:00"))
    assert report["lines_in_window"] == 1
    duplicated = pd.concat([transactions, transactions.iloc[[1]].assign(tx_id="copy:1")])
    matches, report = match_patterns(lines, duplicated, START, END)
    assert report["ambiguous"] == 1
    assert "fixture:1" not in matches.tx_id.tolist()


def test_patterns_never_reach_features(transactions):
    before, encoder = build_graphs(transactions)
    frame = transactions.copy()
    lines, _ = parse_patterns(TEXT)
    match_patterns(lines, frame, START, END)
    pd.testing.assert_frame_equal(frame, transactions)
    assert set(frame.columns) == set(CANONICAL)
    after, _ = build_graphs(frame)
    assert not any("pattern" in name.lower() for name in encoder["feature_names"])
    for split in before:
        assert torch.equal(before[split].edge_attr, after[split].edge_attr)


def test_edge_ids_match_context(transactions):
    graphs, _ = build_graphs(transactions)
    index = ContextIndex(graphs["test"], hops=2, max_edges=20)
    for target in range(graphs["test"].num_edges):
        edges, _ = index.edge_ids(target)
        assert edges == index.context(target).original_edge_indices.tolist()
    assert ContextIndex(graphs["test"], 2, 1).edge_ids(0)[0] is None
