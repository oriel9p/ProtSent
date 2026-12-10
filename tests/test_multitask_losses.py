"""Regression tests for multi-task helpers.

These tests cover DMS CoSENT data loading.
"""

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from protein_pipeline import _load_dms_dataset


def test_load_dms_dataset_respects_max_rows(tmp_path: Path) -> None:
    """Smoke runs should be able to cap DMS construction without loading all rows."""

    file_path = tmp_path / "dms.parquet"
    pq.write_table(
        pa.table(
            {
                "sentence_0": [f"AAA{i}" for i in range(8)],
                "sentence_1": [f"BBB{i}" for i in range(8)],
                "score": [float(i) / 10.0 for i in range(8)],
                "unused": list(range(8)),
            }
        ),
        file_path,
    )

    dataset = _load_dms_dataset(str(file_path), max_rows=3)

    assert len(dataset) == 3
    assert set(dataset.column_names) == {"sentence_0", "sentence_1", "score"}
    assert dataset[0]["sentence_0"] == "AAA0"
    assert dataset[2]["score"] == pytest.approx(0.2)
