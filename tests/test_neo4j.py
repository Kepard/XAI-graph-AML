import uuid

import pandas as pd
import pytest

from xai_aml.data import CANONICAL
from xai_aml.neo4j_store import Neo4jStore


@pytest.mark.integration
def test_neo4j_roundtrip_idempotency_and_provenance(transactions):
    dataset_id = "integration-" + uuid.uuid4().hex
    with Neo4jStore() as store:
        try:
            manifest = {"dataset_id": dataset_id}
            store.import_transactions(transactions, manifest)
            store.import_transactions(transactions, manifest)
            restored = store.fetch_transactions(dataset_id)
            pd.testing.assert_frame_equal(restored, transactions[CANONICAL], check_dtype=False)
            counts = store.query("""
                MATCH (t:Transaction {dataset_id: $id})
                RETURN count(t) AS transactions,
                       sum(COUNT { (:Account)-[:SENT]->(t) }) AS sent,
                       sum(COUNT { (t)-[:TO]->(:Account) }) AS received,
                       COUNT { (:Account {dataset_id: $id})-[:HELD_AT]->(:Bank) } AS held
            """, id=dataset_id)[0]
            # Parallel transfers A→B remain distinct nodes.
            assert counts == {"transactions": 4, "sent": 4, "received": 4, "held": 3}

            store.save_explanation({
                "id": dataset_id + ":explanation", "dataset_id": dataset_id,
                "target_tx_id": "fixture:0", "selected_tx_ids": ["fixture:2", "fixture:1"],
                "selected_scores": [0.9, 0.4], "metrics": {"sufficiency_gap": 0.01},
            })
            store.save_explanation({
                "id": dataset_id + ":explanation", "dataset_id": dataset_id,
                "target_tx_id": "fixture:0", "selected_tx_ids": ["fixture:1"],
                "metrics": {"sufficiency_gap": 0.02},
            })
            saved = store.fetch_explanation(dataset_id + ":explanation")
            assert saved["target_tx_id"] == "fixture:0"
            assert saved["selected_tx_ids"] == ["fixture:1"]
            with pytest.raises(ValueError, match="absent from Neo4j"):
                store.save_explanation({"id": "x", "dataset_id": dataset_id,
                                        "target_tx_id": "missing", "selected_tx_ids": [],
                                        "metrics": {}})

            pattern = {"id": "p:0", "dataset_id": dataset_id, "attempt": 0, "type": "FAN-OUT",
                       "detail": "", "tx_ids": ["fixture:1", "fixture:3"], "lines": [2, 3],
                       "lines_total": 2, "lines_matched": 2, "complete": True}
            store.import_patterns([pattern])
            store.import_patterns([pattern])
            assert store.fetch_patterns(dataset_id) == [pattern]
            with pytest.raises(ValueError, match="absent from Neo4j"):
                store.import_patterns([{**pattern, "id": "p:1", "tx_ids": ["missing"]}])
        finally:
            # Clean up only this test's randomly generated dataset ID.
            store.delete_dataset(dataset_id)
            left = store.query("MATCH (n) WHERE n.dataset_id = $id OR n.id = $id "
                               "RETURN count(n) AS n", id=dataset_id)[0]["n"]
            assert left == 0
