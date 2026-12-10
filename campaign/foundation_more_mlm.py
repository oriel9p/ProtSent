"""Screen unused UniRef50 train row groups for the foundation continuation."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

from campaign import prepare_foundation_data as prep

# Buckets 0-31 were drawn in full. The small draw from bucket 32 overlaps
# the first continuation bucket, so use the actual row groups in its manifest.
FIRST_BUCKET = 32
STOP_BUCKET = prep.UNIREF_STRIPES * prep.UNIREF_ROW_GROUP_STRIDE


def original_groups(original: Path, source: Path, panel_sha: str):
    used = defaultdict(set)
    manifests = sorted(original.glob("mlm-*.parquet"))
    missing = {f"mlm-{i:03d}.parquet" for i in range(FIRST_BUCKET + 1)} - {
        p.name for p in manifests
    }
    if missing:
        raise ValueError(f"Missing original MLM shards: {sorted(missing)}")
    signature = hashlib.sha256()
    for path in manifests:
        sidecar = path.with_suffix(".json").read_bytes()
        signature.update(path.name.encode() + b"\0" + sidecar)
        meta = json.loads(sidecar)
        if (meta["protected_sha256"], meta["polars"], meta["seed"]) != (
            panel_sha,
            pl.__version__,
            prep.SEED,
        ):
            raise ValueError(
                f"Original MLM panel, Polars version or holdout seed differs: {path}"
            )
        for item in meta["inputs"]:
            old = Path(item["path"])
            local = source / old.name
            if (
                old.parts[-5:] != local.parts[-5:]
                or local.stat().st_size != item["bytes"]
            ):
                raise ValueError(
                    f"UniRef50 source differs from the original snapshot: {local}"
                )
            used[old.name].update(item["row_groups"])
    return used, signature.hexdigest()


def fresh_inputs(source: Path, bucket: int, used: dict):
    if not FIRST_BUCKET <= bucket < STOP_BUCKET:
        raise ValueError(
            f"Choose a continuation bucket from {FIRST_BUCKET} to {STOP_BUCKET - 1}"
        )
    files = sorted(source.glob("train-*.parquet"))
    if set(used) != {path.name for path in files}:
        raise ValueError(
            "Pinned UniRef50 training file set differs from the original draw"
        )
    phase, stripe = divmod(bucket, prep.UNIREF_STRIPES)
    inputs, skipped, rows = [], 0, 0
    for path in files[stripe :: prep.UNIREF_STRIPES]:
        metadata = pq.ParquetFile(path).metadata
        candidates = range(phase, metadata.num_row_groups, prep.UNIREF_ROW_GROUP_STRIDE)
        groups = [g for g in candidates if g not in used[path.name]]
        skipped += len(candidates) - len(groups)
        if groups:
            inputs.append({**prep.source_file(path), "row_groups": groups})
            rows += sum(metadata.row_group(g).num_rows for g in groups)
    if not inputs:
        raise ValueError(f"No unused source row groups in UniRef50 bucket {bucket}")
    return inputs, {
        "bucket": bucket,
        "source_rows": rows,
        "fresh_row_groups": sum(len(i["row_groups"]) for i in inputs),
        "prior_row_groups_excluded_in_bucket": skipped,
    }


def build(run: Path, source: Path, bucket: int, threads: int):
    panels = run / "data/panels"
    _, panel_sha = prep.verify_panel(panels)
    used, parent_hash = original_groups(run / "data/train", source, panel_sha)
    inputs, counts = fresh_inputs(source, bucket, used)
    output = run / f"more/data/train/mlm-{bucket:03d}.parquet"
    lineage = {**counts, "original_mlm_manifests_sha256": parent_hash}
    if output.exists():
        for path in (output, output.parent.parent / "dev" / output.name):
            meta = json.loads(path.with_suffix(".json").read_text())
            with path.open("rb") as fh:
                actual = hashlib.file_digest(fh, "sha256").hexdigest()
            if (
                actual != meta["sha256"]
                or meta["protected_sha256"] != panel_sha
                or any(meta.get(k) != value for k, value in lineage.items())
            ):
                raise ValueError(
                    f"Completed continuation shard does not match its lineage: {path}"
                )
        return
    prep.publish_uniref_groups(panels, output, inputs, threads, lineage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=prep.DEFAULT_RUN)
    parser.add_argument("--bucket", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    build(args.run, prep.UNIREF, args.bucket, args.threads)


if __name__ == "__main__":
    main()
