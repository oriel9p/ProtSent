import json
import random

import polars as pl
import pytest

from campaign import prepare_foundation_data as prep


def sequence(index):
    return "".join(random.Random(index).choices("ACDEFGHIKLMNPQRSTVWY", k=100))


def test_cross_matching_prefers_novel_edges_without_losing_pairs():
    rows = []
    for group, counts in {
        "imbalanced": {"a": 2, "b": 1, "c": 1},
        "balanced": {"a": 1, "b": 1, "c": 1, "d": 1},
        "capped": {"a": 40, "b": 40},
        "single": {"a": 4},
    }.items():
        for cluster, count in counts.items():
            rows.extend(
                (group, cluster, sequence(i))
                for i in range(len(rows), len(rows) + count)
            )
    candidates = pl.DataFrame(
        rows, schema=["group_id", "afdb50_cluster_id", "sequence"], orient="row"
    )
    previous = pl.DataFrame(
        [
            ("imbalanced", "a", "b"),
            ("imbalanced", "a", "c"),
            ("balanced", "b", "a"),
            ("balanced", "d", "c"),
        ],
        schema=["group_id", "afdb50_a", "afdb50_b"],
        orient="row",
    )
    pairs = prep.make_cross_pairs(candidates, previous)
    assert dict(pairs.group_by("group_id").len().iter_rows()) == {
        "imbalanced": 2,
        "balanced": 2,
        "capped": 32,
    }
    assert (pairs["afdb50_a"] != pairs["afdb50_b"]).all()
    assert pl.concat([pairs["id_a"], pairs["id_b"]]).n_unique() == pairs.height * 2
    assert prep.incremental_cluster_edges(pairs.lazy(), previous.lazy()) == {
        "distinct_cross_afdb50_edges": 5,
        "new_cross_afdb50_edges": 3,
        "pairs_on_new_cross_afdb50_edges": 34,
    }


def test_extension_candidates_exclude_earlier_lists_and_emitted_members(tmp_path):
    staging = tmp_path / "staging/afdb/bucket=0"
    staging.mkdir(parents=True)
    raw = pl.DataFrame(
        {
            "group_id": ["group"] * 200,
            "afdb50_cluster_id": ["a"] * 100 + ["b"] * 100,
            "sequence": [sequence(i) for i in range(200)],
        }
    )
    raw.write_parquet(staging / "input.parquet", row_group_size=20)
    part = pl.select(pl.lit("group").hash(seed=prep.SEED + 2) % prep.PAIR_PARTS).item()
    initial = prep.afdb_candidates(tmp_path, 0, part)
    expansion = prep.afdb_candidates(tmp_path, 0, part, expanded=True)
    assert initial.height == 8
    assert expansion.height == 96
    earlier = set(initial["sequence"]) | set(expansion["sequence"])
    used = min(set(raw["sequence"]) - earlier)
    previous = pl.DataFrame(
        {"group_id": ["group"], "sequence_a": [used], "sequence_b": [sequence(0)]}
    )
    fresh = prep.fresh_afdb_candidates(tmp_path, 0, part, previous)
    assert fresh.height == 96
    assert set(fresh["sequence"]).isdisjoint(earlier | {used, sequence(0)})
    assert fresh.equals(prep.fresh_afdb_candidates(tmp_path, 0, part, previous))


def test_audit_enforces_caps_cross_only_and_disjoint_members(tmp_path):
    data = tmp_path / "data"
    panel = tmp_path / "panel.parquet"
    pl.DataFrame({"sequence": [sequence(999)]}).write_parquet(panel)
    prep.make_panels(data / "panels", {("fixture", "test"): (panel, ("sequence",))})
    _, panel_sha = prep.verify_panel(data / "panels")
    metadata = {"protected_sha256": panel_sha}

    def pair(index, second):
        return prep.pair_row(
            "train", sequence(2 * index), sequence(2 * index + 1), "a", second
        )

    def write_pairs(name, rows):
        prep.publish(
            pl.DataFrame(rows, schema=prep.PAIR_SCHEMA, orient="row"),
            data / name,
            metadata,
        )

    write_pairs("dev/pairs-dev.parquet", [])
    prep.publish(
        pl.DataFrame({"sequence": [sequence(998)], "length": [100]}),
        data / "train/mlm-000.parquet",
        metadata,
    )
    original = [pair(i, "b") for i in range(32)]
    added = [pair(i, "c") for i in range(32, 64)]
    first_path = "train/pairs-000-0.parquet"
    extension_path = "train/pairs-cross-000-0.parquet"
    write_pairs(first_path, original)
    write_pairs(extension_path, added)
    prep.audit_draw(tmp_path)
    audit = json.loads((data / "draw_audit.json").read_text())
    assert audit["afdb"]["cross_extension"]["new_cross_afdb50_edges"] == 1
    assert audit["afdb"]["cross_extension"]["pairs_on_new_cross_afdb50_edges"] == 32

    write_pairs(first_path, [*original, pair(64, "b")])
    write_pairs(extension_path, [*added, pair(0, "a")])
    with pytest.raises(ValueError) as error:
        prep.audit_draw(tmp_path)
    for check in (
        "afdb_groups_exceeding_cap",
        "afdb_extension_groups_exceeding_cap",
        "afdb_extension_same_or_missing_clusters",
    ):
        assert f"'{check}': 1" in str(error.value)
    assert "'reused_afdb_group_members': 2" in str(error.value)
