"""Screen additional AFDB members for the separate foundation continuation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from campaign import prepare_foundation_data as prep

SCREEN_CHUNK = 250_000
STRIPE_ROWS = 8_192
DEFAULT_CANDIDATES = 500_000
PARTS = prep.AFDB_BUCKETS * prep.PAIR_PARTS
GROUP = "group_id"


def previous_shards(run: Path, bucket: int, part: int) -> list[Path]:
    train = run / "data/train"
    suffix = f"{bucket:03d}-{part}"
    expansion = json.loads((train / f"afdb-expanded-{suffix}.json").read_text())
    return [
        train / f"pairs-{suffix}.parquet",
        *(train / name for name in expansion["shards"]),
        train / f"pairs-cross-{suffix}.parquet",
    ]


def history_manifest(shards: list[Path], panel_sha: str) -> list[dict]:
    manifest = []
    for path in shards:
        entry = json.loads(path.with_suffix(".json").read_text())
        if (
            entry["protected_sha256"] != panel_sha
            or entry["rows"] != pq.ParquetFile(path).metadata.num_rows
        ):
            raise ValueError(f"Unexpected earlier AFDB shard {path}")
        manifest.append({**prep.source_file(path), "sha256": entry["sha256"]})
    return manifest


def members(pairs: pl.LazyFrame, prefix: str) -> pl.LazyFrame:
    key = "sequence" if prefix == "sequence" else "sequence_id"
    return pl.concat(
        pairs.select(GROUP, pl.col(f"{prefix}_{side}").alias(key))
        for side in ("a", "b")
    )


def fresh_candidates(
    run: Path, bucket: int, part: int, earlier: pl.LazyFrame, limit: int
) -> pl.DataFrame:
    remaining = (
        prep.ranked_afdb_members(run, bucket, part)
        .join(
            members(earlier, "sequence"),
            on=[GROUP, "sequence"],
            how="anti",
            maintain_order="left",
        )
        .unique(subset=[GROUP, "sequence"], maintain_order=True)
        .filter(pl.len().over(GROUP) >= 2)
        .pipe(prep.interleave_afdb_members)
        .with_columns(
            pl.int_range(pl.len()).over(GROUP).alias("candidate_rank"),
            pl.col(GROUP).hash(seed=prep.SEED).alias("group_order"),
        )
    )
    # Fill the overall screen budget in rounds so large groups only use
    # the capacity left after smaller groups have contributed. Keep the
    # first two members together when the budget cannot cover every group.
    if limit:
        remaining = remaining.sort(
            (pl.col("candidate_rank").cast(pl.Int64) - 1).clip(lower_bound=0),
            "group_order",
            GROUP,
            "candidate_rank",
        ).head(limit)
    return (
        remaining.filter(pl.len().over(GROUP) >= 2)
        .sort(GROUP, "cluster_draw", "row_draw", "sequence")
        .select(GROUP, "afdb50_cluster_id", "sequence")
        .collect()
    )


def screen_candidates(
    candidates: pl.DataFrame, panel: Path, threads: int
) -> tuple[pl.DataFrame, dict]:
    results = []
    reports = []
    for chunk in candidates.iter_slices(SCREEN_CHUNK):
        kept, report = prep.screen(chunk, panel, threads)
        results.append(kept)
        reports.append(report)
    if not reports:
        return prep.screen(candidates, panel, threads)
    merged = dict(reports[0])
    if any(
        report["protected_sha256"] != merged["protected_sha256"] for report in reports
    ):
        raise ValueError("Protected panel changed between AFDB screening chunks")
    for key in (
        "input_rows",
        "unique_input_sequences",
        "unique_exact_matches",
        "unique_mmseqs_matches",
        "retained_rows",
    ):
        merged[key] = sum(report[key] for report in reports)
    merged["screen_chunks"] = len(reports)
    return pl.concat(results), merged


def balanced_pairs(retained: pl.DataFrame) -> pl.DataFrame:
    # Pair over the whole part to retain cross-cluster matches that would be
    # lost if each MMseqs input chunk were paired independently.
    return prep.make_pairs(retained, max_pairs=retained.height // 2)


def stripe_path(run: Path, bucket: int, part: int, stripe: int) -> Path:
    return (
        run / "more/data/train" / f"pairs-more-{stripe:03d}-{bucket:03d}-{part}.parquet"
    )


def part_path(run: Path, bucket: int, part: int) -> Path:
    return run / "more/data" / f"afdb-part-{bucket:03d}-{part}.json"


def publish_part(
    run: Path, bucket: int, part: int, pairs: pl.DataFrame, metadata: dict
) -> None:
    # Stripe-first names cycle across independent Foldseek groups in different
    # parts. Keep a uniform shuffle within each part so large groups are spread
    # across stripes and cannot accumulate in a single contiguous tail.
    shuffled = pairs.sample(fraction=1, shuffle=True, seed=prep.SEED + metadata["task"])
    files = []
    for stripe, table in enumerate(shuffled.iter_slices(STRIPE_ROWS)):
        output = stripe_path(run, bucket, part, stripe)
        info = {**metadata, "stripe": stripe}
        if output.exists():
            existing = json.loads(output.with_suffix(".json").read_text())
            if existing["rows"] != table.height or any(
                existing.get(key) != value for key, value in info.items()
            ):
                raise ValueError(f"Existing stripe does not match replay of {output}")
        else:
            prep.publish(table, output, info)
        files.append(output.name)
    prep.atomic_json(
        part_path(run, bucket, part),
        {**metadata, "rows": pairs.height, "shards": files},
    )


def draw(run: Path, task: int, threads: int, limit: int) -> None:
    bucket, part = divmod(task, prep.PAIR_PARTS)
    output = part_path(run, bucket, part)
    panel = run / "data/panels"
    _, panel_sha = prep.verify_panel(panel)
    prior = previous_shards(run, bucket, part)
    spec = {
        "task": task,
        "group_bucket": bucket,
        "group_part": part,
        "candidate_limit": limit,
        "polars": pl.__version__,
        "seed": prep.SEED,
        "history": history_manifest(prior, panel_sha),
    }
    if output.is_file():
        actual = json.loads(output.read_text())
        if any(actual.get(key) != value for key, value in spec.items()):
            raise ValueError(f"Draw configuration changed for {output}")
        if any(
            not (output.parent / "train" / name).is_file() for name in actual["shards"]
        ):
            raise ValueError(f"Completed draw has a missing stripe: {output}")
        return
    partition = json.loads((run / "staging/afdb/partition.json").read_text())
    if partition["polars"] != pl.__version__:
        raise ValueError("Use the Polars version that created the AFDB partition")

    candidates = fresh_candidates(run, bucket, part, pl.scan_parquet(prior), limit)
    print(
        f"AFDB {bucket}/{part}: {candidates.height:,} unused candidate members",
        flush=True,
    )
    retained, stats = screen_candidates(candidates, panel, threads)
    pairs = balanced_pairs(retained)
    cross = pairs.select((pl.col("afdb50_a") != pl.col("afdb50_b")).sum()).item()
    publish_part(
        run,
        bucket,
        part,
        pairs,
        {
            **stats,
            **spec,
            "groups": pairs[GROUP].n_unique(),
            "cross_afdb50_pairs": cross,
            "same_afdb50_pairs": pairs.height - cross,
        },
    )


def read_part(
    run: Path, path: Path, panel_sha: str
) -> tuple[pl.DataFrame, dict, list[Path]]:
    metadata = json.loads(path.read_text())
    bucket, part = divmod(metadata["task"], prep.PAIR_PARTS)
    prior = previous_shards(run, bucket, part)
    if (
        not 0 <= bucket < prep.AFDB_BUCKETS
        or part_path(run, bucket, part) != path
        or metadata["group_bucket"] != bucket
        or metadata["group_part"] != part
        or metadata["protected_sha256"] != panel_sha
        or metadata["history"] != history_manifest(prior, panel_sha)
    ):
        raise ValueError(f"Invalid continuation metadata or changed input for {path}")
    stripes = []
    for stripe, name in enumerate(metadata["shards"]):
        data = stripe_path(run, bucket, part, stripe)
        info = json.loads(data.with_suffix(".json").read_text())
        with data.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        if (
            data.name != name
            or info["protected_sha256"] != panel_sha
            or info["task"] != metadata["task"]
            or info["stripe"] != stripe
            or info["sha256"] != checksum
            or info["rows"] != pq.ParquetFile(data).metadata.num_rows
        ):
            raise ValueError(f"Invalid continuation stripe {data}")
        stripes.append(data)
    pairs = (
        pl.read_parquet(stripes) if stripes else pl.DataFrame(schema=prep.PAIR_SCHEMA)
    )
    if pairs.height != metadata["rows"]:
        raise ValueError(f"Invalid row count for {path}")
    return pairs, metadata, prior


def audit(run: Path) -> None:
    more = run / "more/data"
    parts = sorted(more.glob("afdb-part-*.json"))
    if not parts:
        raise ValueError("No finished AFDB continuation parts")
    panel = run / "data/panels"
    _, panel_sha = prep.verify_panel(panel)
    protected = pl.read_parquet(
        panel / "members.parquet", columns=["sequence_id"]
    ).unique()
    dev_groups = pl.read_parquet(
        run / "data/dev/pairs-dev.parquet", columns=[GROUP]
    ).unique()
    totals = Counter()
    largest_group = 0
    declared = []
    for path in parts:
        pairs, metadata, prior = read_part(run, path, panel_sha)
        declared.extend(metadata["shards"])
        rows = pairs.lazy()
        prior_pairs = pl.scan_parquet(prior)
        added = members(rows, "id").collect()
        groups = pairs.select(GROUP).unique()
        bucket = metadata["group_bucket"]
        part = metadata["group_part"]
        if (
            (groups[GROUP].hash(seed=prep.SEED) % prep.AFDB_BUCKETS != bucket).any()
            or (groups[GROUP].hash(seed=prep.SEED + 2) % prep.PAIR_PARTS != part).any()
            or (groups[GROUP].hash(seed=prep.SEED + 1) % 1024 == 0).any()
            or not groups.join(dev_groups, on=GROUP, how="semi").is_empty()
            or not added.join(protected, on="sequence_id", how="semi").is_empty()
            or added.unique().height != added.height
            or pairs["pair_id"].n_unique() != pairs.height
            or (pairs["id_a"] == pairs["id_b"]).any()
            or members(prior_pairs, "id")
            .join(added.lazy(), on=[GROUP, "sequence_id"], how="semi")
            .select(pl.len())
            .collect()
            .item()
            or prior_pairs.join(rows.select("pair_id"), on="pair_id", how="semi")
            .select(pl.len())
            .collect()
            .item()
        ):
            raise ValueError(
                f"AFDB continuation failed exposure or uniqueness checks for {path}"
            )
        group_sizes = pairs.group_by(GROUP).len()
        largest_group = max(largest_group, group_sizes["len"].max() or 0)
        totals["groups"] += groups.height
        totals["pairs"] += pairs.height
        totals["cross_afdb50_pairs"] += (pairs["afdb50_a"] != pairs["afdb50_b"]).sum()
        totals.update(prep.incremental_cluster_edges(rows, prior_pairs))
        for cap in (510, 1022):
            totals[f"pair_residues_at_{cap}_cap"] += sum(
                pairs[side].str.len_bytes().cast(pl.UInt64).clip(upper_bound=cap).sum()
                for side in ("sequence_a", "sequence_b")
            )
    actual = sorted(path.name for path in (more / "train").glob("pairs-more-*.parquet"))
    if sorted(declared) != actual:
        raise ValueError("Incomplete or undeclared AFDB continuation stripes")
    result = {
        **totals,
        "largest_group_pairs": largest_group,
        "parts": len(parts),
        "shards": len(actual),
        "expected_parts": PARTS,
        "protected_sha256": panel_sha,
        "ordered_pair_shards": actual,
    }
    prep.atomic_json(more / "afdb_audit.json", result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "ordered_pair_shards"}, indent=2
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("draw", "audit"))
    parser.add_argument("--run", type=Path, default=prep.DEFAULT_RUN)
    parser.add_argument(
        "--task", type=int, choices=range(PARTS), metavar=f"0..{PARTS - 1}"
    )
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_CANDIDATES,
        help="overall screen budget for one part; 0 screens all unused candidates",
    )
    args = parser.parse_args()
    run = args.run.resolve()
    if args.operation == "audit":
        audit(run)
    else:
        if args.task is None or args.threads < 1 or args.candidates < 0:
            parser.error(
                "draw requires a task, positive threads and a nonnegative candidate budget"
            )
        draw(run, args.task, args.threads, args.candidates)


if __name__ == "__main__":
    main()
