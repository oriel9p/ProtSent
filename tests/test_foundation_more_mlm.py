import json
import random

import polars as pl

from campaign import foundation_more_mlm as more
from campaign import prepare_foundation_data as prep


def test_partial_smoke_excluded_and_fresh_rows_follow_original_holdout(tmp_path):
    rng = random.Random(81)
    options = pl.DataFrame(
        {
            "sequence": [
                "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=100)) for _ in range(7000)
            ]
        }
    ).with_columns(
        (pl.col("sequence").hash(seed=prep.SEED + 5) % 1024 == 0).alias("held")
    )
    held = options.filter(pl.col("held"))["sequence"][0]
    protected, train = options.filter(~pl.col("held"))["sequence"][:2]
    panel = tmp_path / "reference.parquet"
    pl.DataFrame({"sequence": [protected]}).write_parquet(panel)
    prep.make_panels(
        tmp_path / "data/panels", {("fixture", "dev"): (panel, ("sequence",))}
    )

    source = tmp_path / "source"
    source.mkdir()
    for i in range(4):
        seqs = [protected] * 105
        if i == 0:
            seqs[72], seqs[104] = held, train
        pl.DataFrame(
            {"name": [str(j) for j in range(105)], "text": seqs}
        ).write_parquet(source / f"train-{i}.parquet", row_group_size=1)
    for bucket in range(33):
        prep.uniref_shard(
            tmp_path,
            source,
            bucket,
            threads=1,
            row_group_limit=1 if bucket == 32 else None,
        )

    more.build(tmp_path, source, 32, threads=1)
    root = tmp_path / "more/data"
    assert pl.read_parquet(root / "train/mlm-032.parquet")["sequence"].to_list() == [
        train
    ]
    assert pl.read_parquet(root / "dev/mlm-032.parquet")["sequence"].to_list() == [held]
    meta = json.loads((root / "train/mlm-032.json").read_text())
    assert meta["inputs"][0]["row_groups"] == [40, 72, 104]
    assert meta["prior_row_groups_excluded_in_bucket"] == 1
    assert meta["unique_exact_matches"] == 1
    assert meta["source_rows"] == meta["fresh_row_groups"] == 3
    more.build(tmp_path, source, 32, threads=1)
