import json
import random

import polars as pl
import pytest

from campaign import foundation_more_data as more
from campaign import prepare_foundation_data as prep


def protein(seed):
    return "".join(random.Random(seed).choices("ACDEFGHIKLMNPQRSTVWY", k=100))


def materialize(rows):
    return pl.DataFrame(rows, schema=prep.PAIR_SCHEMA, orient="row")


@pytest.fixture
def screened_run(tmp_path):
    assignment = (
        pl.DataFrame({"group_id": [f"g{i}" for i in range(2000)]})
        .filter(pl.col("group_id").hash(seed=prep.SEED + 1) % 1024 != 0)
        .with_columns(
            (pl.col("group_id").hash(seed=prep.SEED) % prep.AFDB_BUCKETS).alias(
                "bucket"
            ),
            (pl.col("group_id").hash(seed=prep.SEED + 2) % prep.PAIR_PARTS).alias(
                "part"
            ),
        )
        .filter(pl.col("bucket") == 0, pl.col("part") == 0)
    )
    groups = assignment["group_id"].head(2).to_list()
    raw = pl.DataFrame(
        [
            (group, "a" if i % 3 else "b", protein(200 * j + i))
            for j, (group, size) in enumerate(zip(groups, (175, 45), strict=True))
            for i in range(size)
        ],
        schema=["group_id", "afdb50_cluster_id", "sequence"],
        orient="row",
    )
    afdb = tmp_path / "raw.parquet"
    raw.write_parquet(afdb, row_group_size=17)
    prep.partition_afdb(afdb, tmp_path)
    panel = tmp_path / "panel.parquet"
    pl.DataFrame({"sequence": [protein(999)]}).write_parquet(panel)
    prep.make_panels(
        tmp_path / "data/panels", {("fixture", "test"): (panel, ("sequence",))}
    )
    _, panel_sha = prep.verify_panel(tmp_path / "data/panels")
    train = tmp_path / "data/train"
    metadata = {"protected_sha256": panel_sha}
    prep.publish(
        materialize([prep.pair_row(groups[0], protein(0), protein(1), "b", "a")]),
        train / "pairs-000-0.parquet",
        metadata,
    )
    prep.publish(
        materialize([prep.pair_row(groups[0], protein(3), protein(4), "b", "a")]),
        train / "pairs-r01-000-0.parquet",
        metadata,
    )
    prep.atomic_json(
        train / "afdb-expanded-000-0.json", {"shards": ["pairs-r01-000-0.parquet"]}
    )
    prep.publish(
        materialize([prep.pair_row(groups[0], protein(6), protein(7), "b", "a")]),
        train / "pairs-cross-000-0.parquet",
        metadata,
    )
    prep.publish(materialize([]), tmp_path / "data/dev/pairs-dev.parquet", metadata)
    return tmp_path, groups, panel_sha


def test_round_robin_budget_counts_unused_members_and_keeps_larger_groups(screened_run):
    run, groups, _ = screened_run
    prior = pl.scan_parquet(more.previous_shards(run, 0, 0))
    selected = more.fresh_candidates(run, 0, 0, prior, 50)
    assert dict(selected.group_by("group_id").len().iter_rows()) == dict.fromkeys(
        groups, 25
    )
    assert not {protein(i) for i in (0, 1, 3, 4, 6, 7)} & set(selected["sequence"])
    assert selected.equals(more.fresh_candidates(run, 0, 0, prior, 50))
    smallest = more.fresh_candidates(run, 0, 0, prior, 2)
    assert smallest.height == 2
    assert smallest["group_id"].n_unique() == 1

    all_candidates = more.fresh_candidates(run, 0, 0, prior, 0)
    pairs = more.balanced_pairs(all_candidates)
    assert dict(pairs.group_by("group_id").len().iter_rows()) == {
        groups[0]: (175 - 6) // 2,
        groups[1]: 45 // 2,
    }
    assert (pairs["afdb50_a"] != pairs["afdb50_b"]).sum() == 71
    assert len(set(pairs["id_a"]) | set(pairs["id_b"])) == pairs.height * 2


def test_audit_rejects_prior_pair_and_member_reuse(screened_run, monkeypatch):
    run, _, panel_sha = screened_run
    prior = more.previous_shards(run, 0, 0)
    original = pl.scan_parquet(prior)
    pairs = more.balanced_pairs(more.fresh_candidates(run, 0, 0, original, 50))
    metadata = {
        "protected_sha256": panel_sha,
        "task": 0,
        "group_bucket": 0,
        "group_part": 0,
        "history": more.history_manifest(prior, panel_sha),
    }
    monkeypatch.setattr(more, "STRIPE_ROWS", 7)
    more.publish_part(run, 0, 0, pairs, metadata)
    more.publish_part(run, 0, 0, pairs, metadata)
    more.audit(run)
    result = json.loads((run / "more/data/afdb_audit.json").read_text())
    assert result["groups"] == 2
    assert result["pairs"] == 24
    assert result["pair_residues_at_510_cap"] == 4800
    assert result["shards"] == 4
    assert result["ordered_pair_shards"] == [
        f"pairs-more-{i:03d}-000-0.parquet" for i in range(4)
    ]

    output = more.stripe_path(run, 0, 0, 0)
    stripe = pl.read_parquet(output)
    prep.publish(
        pl.concat([original.collect(), stripe.slice(3)]),
        output,
        {**metadata, "stripe": 0},
    )
    with pytest.raises(ValueError, match="failed exposure or uniqueness"):
        more.audit(run)
