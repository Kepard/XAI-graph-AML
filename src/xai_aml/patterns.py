"""Parse IBM's ground truth for laundering attempts grouped by pattern."""

import re

import pandas as pd

from xai_aml.data import COLUMNS, canonical_frame

PATTERN_TYPES = ("FAN-OUT", "FAN-IN", "CYCLE", "GATHER-SCATTER", "SCATTER-GATHER",
                 "STACK", "BIPARTITE", "RANDOM")
# Match all IBM columns except the label. Identical transfers are ambiguous.
KEY = ["timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
       "receiving_currency", "amount_paid", "payment_currency", "payment_format"]
_BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)(?::\s*(.*))?$")
_END = re.compile(r"^END LAUNDERING ATTEMPT - ([A-Z-]+)$")


def parse_patterns(text):
    """Return one row per pattern transaction with its attempt number and type."""
    rows, attempts, current = [], [], None
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if begin := _BEGIN.match(line):
            if current is not None:
                raise ValueError(f"Line {number}: the previous attempt has no closing marker.")
            if begin.group(1) not in PATTERN_TYPES:
                raise ValueError(f"Line {number}: unknown pattern {begin.group(1)}.")
            current = {"attempt": len(attempts), "pattern_type": begin.group(1),
                       "pattern_detail": (begin.group(2) or "").strip()}
            attempts.append(current)
        elif end := _END.match(line):
            if current is None or end.group(1) != current["pattern_type"]:
                raise ValueError(f"Line {number}: the attempt's closing marker does not match.")
            current = None
        else:
            fields = line.split(",")
            if current is None or len(fields) != len(COLUMNS):
                raise ValueError(f"Line {number}: a transaction is outside an attempt or malformed.")
            rows.append({"attempt": current["attempt"], "line": number,
                         **dict(zip(COLUMNS, fields))})
    if current is not None:
        raise ValueError("The final attempt has no closing marker.")
    raw = pd.DataFrame(rows, columns=["attempt", "line", *COLUMNS])
    lines = pd.concat([raw[["attempt", "line"]], canonical_frame(raw)], axis=1)
    return lines, pd.DataFrame(attempts)


def read_patterns(path):
    return parse_patterns(path.read_text())


def match_patterns(lines, frame, start, end):
    """Match each pattern line in the window to exactly one transaction.

    Return one row per match (attempt, tx_id, split) and a numeric report.
    Treat multiple matches for a line as ambiguous and leave it unmatched.
    """
    inside = lines[(lines.timestamp >= int(start.timestamp()))
                   & (lines.timestamp < int(end.timestamp()))]
    candidates = inside.merge(frame[KEY + ["tx_id", "split", "label"]], on=KEY,
                              how="left", suffixes=("", "_frame"), validate="many_to_many")
    counts = candidates.groupby("line").tx_id.count()
    unique_lines = counts.index[counts == 1]
    matches = candidates[candidates.line.isin(unique_lines)]
    if matches.tx_id.duplicated().any():
        raise ValueError("A transaction matches multiple pattern lines.")
    positives = frame[frame.label == 1]
    report = {
        "lines_total": len(lines),
        "lines_in_window": len(inside),
        "matched": len(unique_lines),
        "unmatched": int((counts == 0).sum()),
        "ambiguous": int((counts > 1).sum()),
        "matched_with_label_0": int((matches.label_frame != 1).sum()),
        "match_rate": len(unique_lines) / len(inside) if len(inside) else None,
        "positives_in_window": len(positives),
        "positives_unclassified": int((~positives.tx_id.isin(matches.tx_id)).sum()),
    }
    return matches[["attempt", "line", "tx_id", "split"]].reset_index(drop=True), report


def pattern_summary(frame, matches, attempts):
    """Count positives per split by pattern and count those outside recorded patterns."""
    typed = matches.merge(attempts[["attempt", "pattern_type"]], on="attempt")
    summary = {}
    for split in ("train", "validation", "test"):
        part = typed[typed.split == split]
        positives = frame[(frame.split == split) & (frame.label == 1)]
        summary[split] = {
            "positive": len(positives),
            "unclassified": int((~positives.tx_id.isin(part.tx_id)).sum()),
            "by_type": {t: int((part.pattern_type == t).sum()) for t in PATTERN_TYPES},
            "attempts": int(part.attempt.nunique()),
        }
    return summary


def pattern_records(matches, lines, attempts, dataset_id, patterns_sha256):
    """Build a Pattern node for each attempt at least partly visible in the window."""
    totals = lines.groupby("attempt").size()
    records = []
    for attempt, part in matches.groupby("attempt"):
        info = attempts.loc[attempts.attempt == attempt].iloc[0]
        part = part.sort_values("line")
        records.append({
            "id": f"{patterns_sha256[:16]}:{attempt}", "dataset_id": dataset_id,
            "attempt": int(attempt), "type": info.pattern_type, "detail": info.pattern_detail,
            "tx_ids": part.tx_id.tolist(), "lines": part.line.astype(int).tolist(),
            "lines_total": int(totals[attempt]), "lines_matched": len(part),
            "complete": len(part) == int(totals[attempt]),
        })
    return records
