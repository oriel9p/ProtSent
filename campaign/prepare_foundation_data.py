#!/usr/bin/env python3
"""Prepare filtered AFDB relations and UniRef50 sequences for foundation training."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import combinations, groupby
from operator import itemgetter
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from decontaminate_pretrain import resolve_mmseqs, run_search

DEFAULT_RUN = Path("/storage/users/ddofer/protsent_foundation")
AFDB = (
    Path(os.environ.get("PROTSENT_DATA_DIR", "/storage/users/ddofer/data"))
    / "afdb_sorted.parquet"
)
HF_HUB = Path(os.environ.get("HF_HOME", "/storage/models/hf_home")) / "hub"
UNIREF = (
    HF_HUB
    / "datasets--agemagician--uniref50_09012025"
    / "snapshots/602f7b291ba88cf9f32d2191b066482948f84444/data"
)
SEED = 19
AFDB_BUCKETS = 32
PAIR_PARTS = 4
PAIR_DRAWS = 8
MAX_PAIRS_PER_DRAW = 4
ORIGINAL_PAIR_CAP = PAIR_DRAWS * MAX_PAIRS_PER_DRAW
EXTENSION_PAIR_CAP = 32
EXPANDED_MEMBER_LIMIT = 96
UNIREF_STRIPES = 4
UNIREF_ROW_GROUP_STRIDE = 32


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        os.fchmod(handle.fileno(), 0o640)
        json.dump(value, handle, indent=2)
        handle.write("\n")
    Path(handle.name).replace(path)


def source_file(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def partition_afdb(source: Path, run: Path) -> None:
    """Co-locate every fragment of each Foldseek group in one working bucket."""
    stage = run / "staging"
    stage.mkdir(parents=True, exist_ok=True)
    target = stage / "afdb"
    spec = {
        "source": source_file(source),
        "polars": pl.__version__,
        "seed": SEED,
        "buckets": AFDB_BUCKETS,
        "dev_group_modulus": 1024,
    }
    if target.exists():
        if json.loads((target / "partition.json").read_text()) != spec:
            raise ValueError(f"Partition settings changed in {target}")
        return
    with tempfile.TemporaryDirectory(dir=stage, prefix="group-") as tmp:
        work = Path(tmp) / "afdb"
        group_hash = pl.col("group_id").hash(seed=SEED)
        dev = pl.col("group_id").hash(seed=SEED + 1) % 1024 == 0
        grouped = (
            pl.scan_parquet(source)
            .select("sequence", "group_id", "afdb50_cluster_id")
            .with_columns(pl.col("sequence").str.to_uppercase())
            .with_columns(
                pl.when(dev)
                .then(pl.lit(AFDB_BUCKETS))
                .otherwise(group_hash % AFDB_BUCKETS)
                .cast(pl.UInt8)
                .alias("bucket"),
            )
        )
        grouped.sink_parquet(
            pl.PartitionBy(work, key="bucket", include_key=False),
            compression="zstd",
            row_group_size=64_000,
            mkdir=True,
            engine="streaming",
        )
        atomic_json(work / "partition.json", spec)
        work.rename(target)
    print(f"Grouped AFDB fragments under {target}", flush=True)


def pinned_panel_sources() -> dict[tuple[str, str], tuple[Path, tuple[str, ...]]]:
    def snapshot(repo: str, revision: str) -> Path:
        return HF_HUB / f"datasets--{repo}" / "snapshots" / revision

    solubility = snapshot(
        "proteinea--solubility", "f5d61354d710c003848c74434f604ebf57f7208e"
    )
    deeploc = snapshot("proteinea--deeploc", "beb94a27e4c1bcc0c91f3305f5d374fb182cf8d8")
    binaryloc = snapshot(
        "mila-intel--ProtST-BinaryLocalization",
        "122a0d5ff4eb8670088a08b24c1ea2ee5279206a",
    )
    temperature = (
        snapshot(
            "biomap-research--temperature_stability",
            "2be3ed14210755a97e5e4587a719bcdf41136b0a",
        )
        / "data"
    )
    ss3 = (
        snapshot(
            "agemagician--NetSurfP-SS3", "98b20d9e7cce65690cac4b3d6a4e70fb605af10a"
        )
        / "data"
    )
    disprot = (
        Path(os.environ.get("PROTBENCH_DIR", ROOT.parent / "ProtBench"))
        / "data/disprot"
    )
    scope = (
        snapshot("tattabio--scope40_test", "0c9e085c1883336839ecdfbac788fadb68218087")
        / "data"
    )
    cath = snapshot(
        "GrimSqueaker--cath43-eat", "26c3a3e28d559488f13dc0a85641b7c37329cf65"
    )
    dgeb = (
        snapshot("tattabio--arch_retrieval", "a19124322604a21b26b1b3c13a1bd0b8a63c9f7b")
        / "data"
    )
    bernett = (
        snapshot(
            "Synthyra--bernett_gold_ppi", "bd0fed01f6699e3c1ebe1fd6542bb4f3a6640287"
        )
        / "data"
    )
    fold = (
        snapshot(
            "biomap-research--fold_prediction",
            "2d86a80bccc003088971d270d6aa6f43f9105edb",
        )
        / "data"
    )
    return {
        ("solubility", "dev"): (
            solubility / "solubility_validation.csv",
            ("sequences",),
        ),
        ("solubility", "test"): (solubility / "solubility_testing.csv", ("sequences",)),
        ("subcellular_loc", "dev_pool"): (deeploc / "deeploc_train.csv", ("input",)),
        ("subcellular_loc", "test"): (deeploc / "deeploc_test.csv", ("input",)),
        ("binary_subcellular_localization", "dev"): (
            binaryloc / "binary-localization_validation.csv",
            ("prot_seq",),
        ),
        ("binary_subcellular_localization", "test"): (
            binaryloc / "binary-localization_test.csv",
            ("prot_seq",),
        ),
        ("temperature_stability", "dev"): (
            temperature / "valid-00000-of-00001.parquet",
            ("seq",),
        ),
        ("temperature_stability", "test"): (
            temperature / "test-00000-of-00001.parquet",
            ("seq",),
        ),
        ("ss3", "dev"): (ss3 / "validation-00000-of-00001.parquet", ("input",)),
        ("ss3", "test"): (ss3 / "test-00000-of-00001.parquet", ("input",)),
        ("disprot", "dev"): (
            disprot / "validation/data-00000-of-00001.arrow",
            ("sequence",),
        ),
        ("disprot", "test"): (
            disprot / "test/data-00000-of-00001.arrow",
            ("sequence",),
        ),
        ("scope40", "test_gallery"): (
            scope / "train-00000-of-00001.parquet",
            ("sequence",),
        ),
        ("cath_eat", "dev"): (cath / "val200.jsonl", ("sequence",)),
        ("cath_eat", "test"): (cath / "test_h.jsonl", ("sequence",)),
        ("cath_eat", "gallery"): (cath / "lookup69k.jsonl", ("sequence",)),
        ("dgeb_arch_retrieval", "test"): (
            dgeb / "test-00000-of-00001.parquet",
            ("Sequence",),
        ),
        ("dgeb_arch_retrieval", "gallery"): (
            dgeb / "train-00000-of-00001.parquet",
            ("Sequence",),
        ),
        ("ppi_bernett", "dev"): (
            bernett / "valid-00000-of-00001.parquet",
            ("SeqA", "SeqB"),
        ),
        ("ppi_bernett", "test"): (
            bernett / "test-00000-of-00001.parquet",
            ("SeqA", "SeqB"),
        ),
        ("remote_homology", "test"): (fold / "test-00000-of-00001.parquet", ("seq",)),
    }


def read_panel(path: Path, columns: tuple[str, ...]) -> pl.DataFrame:
    if path.suffix == ".parquet":
        return pl.read_parquet(path, columns=list(columns))
    if path.suffix == ".csv":
        return pl.read_csv(path, columns=list(columns), infer_schema=False)
    if path.suffix == ".jsonl":
        return pl.read_ndjson(path).select(columns)
    if path.suffix == ".arrow":
        return pl.read_ipc_stream(path, columns=list(columns))
    raise ValueError(f"Unsupported panel file {path}")


def normalized(sequence: str) -> str:
    return "".join(sequence.split()).upper()


def make_panels(
    output: Path, sources: dict[tuple[str, str], tuple[Path, tuple[str, ...]]]
) -> None:
    specs = [
        {"task": task, "role": role, "columns": columns, **source_file(path)}
        for (task, role), (path, columns) in sources.items()
    ]
    if output.exists():
        actual = json.loads((output / "panels.json").read_text())["sources"]
        if actual != json.loads(json.dumps(specs)):
            raise ValueError(f"Frozen panel source files changed at {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    exact = {}
    members = []
    for spec in specs:
        path = Path(spec["path"])
        table = read_panel(path, spec["columns"])
        if not table.height:
            raise ValueError(f"Empty protected panel {path}")
        count = len(members)
        n_empty = 0
        sequences = set()
        for row_number, row in enumerate(table.iter_rows()):
            for column, sequence in zip(spec["columns"], row, strict=True):
                sequence = normalized(sequence) if sequence else ""
                if not sequence:
                    n_empty += 1
                    continue
                sequence_id = exact.get(sequence)
                if sequence_id is None:
                    sequence_id = digest(sequence)
                    exact[sequence] = sequence_id
                sequences.add(sequence_id)
                members.append(
                    (spec["task"], spec["role"], row_number, column, sequence_id)
                )
        if not sequences:
            raise ValueError(f"No protected protein sequences in {path}")
        print(
            f"Protecting {spec['task']} {spec['role']}: "
            f"{len(members) - count:,} sequences ({len(sequences):,} unique, {n_empty:,} empty cells)",
            flush=True,
        )
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="panels-") as tmp:
        work = Path(tmp) / "panels"
        work.mkdir()
        fasta = work / "protected.fasta"
        with fasta.open("w") as handle:
            for seq in sorted(exact):
                handle.write(f">{exact[seq]}\n{seq}\n")
        pl.DataFrame(
            members,
            schema={
                "task": pl.String,
                "role": pl.String,
                "row": pl.UInt64,
                "column": pl.String,
                "sequence_id": pl.String,
            },
            orient="row",
        ).write_parquet(work / "members.parquet")
        with fasta.open("rb") as handle:
            panel_sha = hashlib.file_digest(handle, "sha256").hexdigest()
        atomic_json(
            work / "panels.json",
            {
                "sources": specs,
                "unique_sequences": len(exact),
                "panel_cells": len(members),
                "sha256": panel_sha,
            },
        )
        work.rename(output)
    print(
        f"Published {len(exact):,} unique protected sequences in {output}", flush=True
    )


def verify_panel(folder: Path) -> tuple[Path, str]:
    metadata = json.loads((folder / "panels.json").read_text())
    protected = folder / "protected.fasta"
    with protected.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != metadata["sha256"] or metadata["unique_sequences"] < 1:
        raise ValueError(f"Invalid frozen panel in {folder}")
    return protected, actual


def valid_sequences(data: pl.LazyFrame) -> pl.LazyFrame:
    return data.filter(
        pl.col("sequence").str.len_bytes().is_between(8, 65_534)
        & pl.col("sequence").str.contains(r"^[A-Z]+$")
    )


def screen(
    data: pl.DataFrame, panel_folder: Path, threads: int
) -> tuple[pl.DataFrame, dict]:
    panel, panel_sha = verify_panel(panel_folder)
    with panel.open() as handle:
        protected = {line.rstrip("\n") for line in handle if not line.startswith(">")}
    candidates = data.get_column("sequence").unique().sort().to_list()
    exact = {seq for seq in candidates if seq in protected}
    queries = [seq for seq in candidates if seq not in exact]
    with tempfile.TemporaryDirectory(prefix="protsent-dc40-") as tmp:
        work = Path(tmp)
        query_fasta = work / "candidates.fasta"
        with query_fasta.open("w") as handle:
            for index, sequence in enumerate(queries):
                handle.write(f">{index}\n{sequence}\n")
        homologs = set()
        if queries:
            hits = work / "hits.tsv"
            run_search(
                resolve_mmseqs(),
                query_fasta,
                panel,
                hits,
                work / "mmseqs",
                min_seq_id=0.4,
                cov=0.8,
                cov_mode=1,
                threads=threads,
                prefilter="kmer",
                sensitivity=7.5,
                timeout=10_800,
            )
            with hits.open() as handle:
                for line in handle:
                    homologs.add(queries[int(line.split("\t", 1)[0])])
    filtered = data.filter(~pl.col("sequence").is_in(exact | homologs))
    return filtered, {
        "protected_sha256": panel_sha,
        "input_rows": data.height,
        "unique_input_sequences": len(candidates),
        "unique_exact_matches": len(exact),
        "unique_mmseqs_matches": len(homologs),
        "retained_rows": filtered.height,
        "min_seq_id": 0.4,
        "min_coverage": 0.8,
        "coverage_side": "benchmark",
        "prefilter": "MMseqs2 k-mer",
        "sensitivity": 7.5,
    }


def ranked_afdb_members(run: Path, bucket: int, part: int | None) -> pl.LazyFrame:
    source = run / f"staging/afdb/bucket={bucket}"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing grouped AFDB bucket {source}")
    data = valid_sequences(pl.scan_parquet(sorted(source.glob("*.parquet")))).filter(
        pl.col("group_id").str.len_bytes() > 0,
        pl.col("afdb50_cluster_id").str.len_bytes() > 0,
    )
    if part is not None:
        data = data.filter(pl.col("group_id").hash(seed=SEED + 2) % PAIR_PARTS == part)
    return (
        data.unique(subset=["group_id", "afdb50_cluster_id", "sequence"])
        .with_columns(
            pl.col("sequence").hash(seed=SEED + 3).alias("row_draw"),
            pl.col("afdb50_cluster_id").hash(seed=SEED + 4).alias("cluster_draw"),
        )
        .sort("group_id", "afdb50_cluster_id", "row_draw", "sequence")
    )


def interleave_afdb_members(data: pl.LazyFrame) -> pl.LazyFrame:
    return data.with_columns(
        pl.int_range(pl.len()).over("group_id", "afdb50_cluster_id").alias("member")
    ).sort(
        "group_id",
        "member",
        "cluster_draw",
        "row_draw",
        "afdb50_cluster_id",
        "sequence",
    )


def afdb_candidates(
    run: Path, bucket: int, part: int | None, *, expanded: bool = False
) -> pl.DataFrame:
    data = ranked_afdb_members(run, bucket, part)
    if expanded:
        # Interleave sequence clusters. A group with one cluster can still
        # supply new same-cluster pairs if it has enough different sequences.
        data = (
            interleave_afdb_members(data)
            .group_by("group_id", maintain_order=True)
            .head(EXPANDED_MEMBER_LIMIT)
        )
    else:
        # Draw across AFDB50 clusters first, with enough candidates per cluster
        # to leave a fallback after filtering groups with limited diversity.
        data = (
            data.group_by("group_id", "afdb50_cluster_id", maintain_order=True)
            .head(4)
            .filter(pl.col("cluster_draw").rank("dense").over("group_id") <= 12)
        )
    return (
        data.filter(pl.len().over("group_id") >= 2)
        .sort("group_id", "cluster_draw", "row_draw", "afdb50_cluster_id", "sequence")
        .select("group_id", "afdb50_cluster_id", "sequence")
        .collect()
    )


PAIR_SCHEMA = {
    "sequence_a": pl.String,
    "sequence_b": pl.String,
    "group_id": pl.String,
    "id_a": pl.String,
    "id_b": pl.String,
    "afdb50_a": pl.String,
    "afdb50_b": pl.String,
    "length": pl.UInt32,
    "pair_id": pl.String,
}


def distinct_cluster_members(rows) -> dict[str, list[str]]:
    cluster_members = defaultdict(list)
    seen = set()
    for _, cluster, sequence in rows:
        if sequence not in seen:
            cluster_members[cluster].append(sequence)
            seen.add(sequence)
    return cluster_members


def pair_row(group: str, a: str, b: str, first: str, second: str) -> tuple:
    a_id, b_id = digest(a), digest(b)
    pair_id = digest("\0".join((group, *sorted((a_id, b_id)))))
    return a, b, group, a_id, b_id, first, second, max(len(a), len(b)), pair_id


def make_pairs(data: pl.DataFrame, max_pairs: int = MAX_PAIRS_PER_DRAW) -> pl.DataFrame:
    pairs = []
    for group, rows in groupby(data.iter_rows(), key=itemgetter(0)):
        cluster_members = distinct_cluster_members(rows)
        pool = [
            (-len(members), cluster) for cluster, members in cluster_members.items()
        ]
        heapq.heapify(pool)
        for _ in range(max_pairs):
            if not pool:
                break
            _, first = heapq.heappop(pool)
            second = heapq.heappop(pool)[1] if pool else first
            a_members, b_members = cluster_members[first], cluster_members[second]
            if first == second and len(a_members) < 2:
                break
            a, b = a_members.pop(), b_members.pop()
            pairs.append(pair_row(group, a, b, first, second))
            for cluster in dict.fromkeys((first, second)):
                if cluster_members[cluster]:
                    heapq.heappush(pool, (-len(cluster_members[cluster]), cluster))
    return pl.DataFrame(pairs, schema=PAIR_SCHEMA, orient="row")


def publish(data: pl.DataFrame, path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".partial-", delete=False
    ) as fh:
        os.fchmod(fh.fileno(), 0o640)
        temporary = Path(fh.name)
    try:
        data.write_parquet(temporary, compression="zstd", row_group_size=4096)
        if pl.scan_parquet(temporary).select(pl.len()).collect().item() != data.height:
            raise RuntimeError(f"Output row count changed for {path}")
        with temporary.open("rb") as fh:
            sha = hashlib.file_digest(fh, "sha256").hexdigest()
        atomic_json(
            path.with_suffix(".json"), {**metadata, "rows": data.height, "sha256": sha}
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Published {data.height:,} rows at {path}", flush=True)


def pair_shard(run: Path, bucket: int, part: int | None, threads: int) -> None:
    dev = bucket == AFDB_BUCKETS
    panel_folder = run / ("data/external_panels" if dev else "data/panels")
    name = "dev/pairs-dev" if dev else f"train/pairs-{bucket:03d}-{part}"
    output = run / "data" / f"{name}.parquet"
    if output.is_file():
        return
    candidates = afdb_candidates(run, bucket, part)
    print(
        f"AFDB {bucket}/{part}: {candidates.height:,} sampled group members", flush=True
    )
    filtered, stats = screen(candidates, panel_folder, threads)
    pairs = make_pairs(filtered)
    cross = pairs.select((pl.col("afdb50_a") != pl.col("afdb50_b")).sum()).item()
    publish(
        pairs,
        output,
        {
            **stats,
            "group_bucket": bucket,
            "group_part": part,
            "seed": SEED,
            "groups": pairs.get_column("group_id").n_unique(),
            "cross_afdb50_pairs": cross,
            "same_afdb50_pairs": pairs.height - cross,
            "partition": json.loads((run / "staging/afdb/partition.json").read_text()),
        },
    )


def expanded_afdb_shard(run: Path, bucket: int, part: int, threads: int) -> None:
    train = run / "data/train"
    initial = train / f"pairs-{bucket:03d}-{part}.parquet"
    done = train / f"afdb-expanded-{bucket:03d}-{part}.json"
    if done.is_file():
        return

    candidates = afdb_candidates(run, bucket, part, expanded=True)
    existing = pl.read_parquet(
        initial, columns=["group_id", "sequence_a", "sequence_b"]
    )
    used = pl.concat(
        existing.select("group_id", pl.col(side).alias("sequence"))
        for side in ("sequence_a", "sequence_b")
    )
    candidates = candidates.join(
        used, on=["group_id", "sequence"], how="anti", maintain_order="left"
    ).filter(pl.len().over("group_id") >= 2)
    print(
        f"Expanded AFDB {bucket}/{part}: {candidates.height:,} unused group members",
        flush=True,
    )
    filtered, stats = screen(candidates, run / "data/panels", threads)
    pairs = make_pairs(filtered, max_pairs=MAX_PAIRS_PER_DRAW * (PAIR_DRAWS - 1))
    pairs = pairs.with_columns(
        (pl.int_range(pl.len()).over("group_id") // MAX_PAIRS_PER_DRAW + 1).alias(
            "draw"
        )
    )
    published = []
    for draw in range(1, PAIR_DRAWS):
        shard = pairs.filter(pl.col("draw") == draw).drop("draw")
        if not shard.height:
            continue
        output = train / f"pairs-r{draw:02d}-{bucket:03d}-{part}.parquet"
        cross = shard.select((pl.col("afdb50_a") != pl.col("afdb50_b")).sum()).item()
        if not output.is_file():
            publish(
                shard,
                output,
                {
                    **stats,
                    "group_bucket": bucket,
                    "group_part": part,
                    "draw": draw,
                    "max_pairs_per_draw": MAX_PAIRS_PER_DRAW,
                    "max_pairs_across_draws": MAX_PAIRS_PER_DRAW * PAIR_DRAWS,
                    "seed": SEED,
                    "groups": shard.get_column("group_id").n_unique(),
                    "cross_afdb50_pairs": cross,
                    "same_afdb50_pairs": shard.height - cross,
                    "first_draw": source_file(initial),
                },
            )
        published.append(output.name)
    atomic_json(
        done,
        {
            **stats,
            "new_pairs": pairs.height,
            "group_bucket": bucket,
            "group_part": part,
            "shards": published,
        },
    )


def fresh_afdb_candidates(
    run: Path, bucket: int, part: int, previous: pl.DataFrame
) -> pl.DataFrame:
    used = pl.concat(
        previous.select("group_id", pl.col(side).alias("sequence"))
        for side in ("sequence_a", "sequence_b")
    )
    # Reconstruct both earlier candidate lists, including screened members that
    # never reached a pair. Exclude exact duplicates even across cluster IDs.
    ranked = interleave_afdb_members(ranked_afdb_members(run, bucket, part))
    first_draw = (pl.col("member") < 4) & (
        pl.col("cluster_draw").rank("dense").over("group_id") <= 12
    )
    expansion = pl.int_range(pl.len()).over("group_id") < EXPANDED_MEMBER_LIMIT
    return (
        ranked.with_columns((first_draw | expansion).alias("earlier_candidate"))
        .filter(~pl.col("earlier_candidate").any().over("group_id", "sequence"))
        .join(
            used.lazy(), on=["group_id", "sequence"], how="anti", maintain_order="left"
        )
        .unique(subset=["group_id", "sequence"], maintain_order=True)
        .pipe(interleave_afdb_members)
        .group_by("group_id", maintain_order=True)
        .head(EXPANDED_MEMBER_LIMIT)
        .filter(pl.col("afdb50_cluster_id").n_unique().over("group_id") >= 2)
        .select("group_id", "afdb50_cluster_id", "sequence")
        .collect()
    )


def make_cross_pairs(data: pl.DataFrame, previous: pl.DataFrame) -> pl.DataFrame:
    history = defaultdict(Counter)
    for group, a, b in previous.select("group_id", "afdb50_a", "afdb50_b").iter_rows():
        if a != b:
            history[group][tuple(sorted((a, b)))] += 1

    pairs = []
    for group, rows in groupby(data.iter_rows(), key=itemgetter(0)):
        members = distinct_cluster_members(rows)
        counts = {cluster: len(sequences) for cluster, sequences in members.items()}
        total = sum(counts.values())
        largest = max(counts.values())
        limit = min(EXTENSION_PAIR_CAP, total // 2, total - largest)
        edge_counts = history[group]
        for remaining_pairs in range(limit - 1, -1, -1):
            active = [cluster for cluster, count in counts.items() if count]
            largest_clusters = sorted(active, key=counts.__getitem__, reverse=True)[:3]
            total -= 2
            # Two endpoints can only reduce the sizes of two clusters. The
            # three largest suffice to check that enough cross pairs remain.
            feasible = (
                edge
                for edge in combinations(sorted(active), 2)
                if max(counts[c] - (c in edge) for c in largest_clusters)
                <= total - remaining_pairs
            )
            first, second = min(
                feasible,
                key=lambda edge: (
                    edge_counts[edge],
                    -sum(counts[c] for c in edge),
                    edge,
                ),
            )
            edge_counts[first, second] += 1
            counts[first] -= 1
            counts[second] -= 1
            pairs.append(
                pair_row(
                    group, members[first].pop(), members[second].pop(), first, second
                )
            )
    return pl.DataFrame(pairs, schema=PAIR_SCHEMA, orient="row")


def cross_edges(pairs: pl.LazyFrame) -> pl.LazyFrame:
    return pairs.filter(pl.col("afdb50_a") != pl.col("afdb50_b")).select(
        "group_id",
        pl.min_horizontal("afdb50_a", "afdb50_b").alias("cluster_a"),
        pl.max_horizontal("afdb50_a", "afdb50_b").alias("cluster_b"),
    )


def incremental_cluster_edges(pairs: pl.LazyFrame, original: pl.LazyFrame) -> dict:
    keys = ["group_id", "cluster_a", "cluster_b"]
    original_edges = (
        cross_edges(original).unique().with_columns(pl.lit(True).alias("seen"))
    )
    return (
        cross_edges(pairs)
        .group_by(keys)
        .len()
        .join(original_edges, on=keys, how="left")
        .select(
            pl.len().alias("distinct_cross_afdb50_edges"),
            pl.col("seen").is_null().sum().alias("new_cross_afdb50_edges"),
            pl.col("len")
            .filter(pl.col("seen").is_null())
            .sum()
            .alias("pairs_on_new_cross_afdb50_edges"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )


def cross_extension_shard(run: Path, bucket: int, part: int, threads: int) -> None:
    train = run / "data/train"
    output = train / f"pairs-cross-{bucket:03d}-{part}.parquet"
    if output.is_file():
        return
    marker = train / f"afdb-expanded-{bucket:03d}-{part}.json"
    earlier_expansion = json.loads(marker.read_text())
    partition = json.loads((run / "staging/afdb/partition.json").read_text())
    if partition["polars"] != pl.__version__:
        raise ValueError(
            "AFDB extension requires the Polars version of the original draw"
        )
    previous = pl.read_parquet(
        [train / f"pairs-{bucket:03d}-{part}.parquet"]
        + [train / name for name in earlier_expansion["shards"]],
        columns=["group_id", "sequence_a", "sequence_b", "afdb50_a", "afdb50_b"],
    )
    if (previous.group_by("group_id").len()["len"] > ORIGINAL_PAIR_CAP).any():
        raise ValueError(
            f"Original AFDB pairs exceeded the group cap in bucket {bucket}/{part}"
        )
    candidates = fresh_afdb_candidates(run, bucket, part, previous)
    print(
        f"Cross-AFDB50 extension {bucket}/{part}: {candidates.height:,} fresh group members",
        flush=True,
    )
    filtered, stats = screen(candidates, run / "data/panels", threads)
    pairs = make_cross_pairs(filtered, previous)
    edge_stats = incremental_cluster_edges(pairs.lazy(), previous.lazy())
    shuffle_seed = SEED + bucket * PAIR_PARTS + part
    publish(
        pairs.sample(fraction=1, shuffle=True, seed=shuffle_seed),
        output,
        {
            **stats,
            **edge_stats,
            "group_bucket": bucket,
            "group_part": part,
            "shuffle_seed": shuffle_seed,
            "max_extension_pairs_per_group": EXTENSION_PAIR_CAP,
            "max_total_pairs_per_group": ORIGINAL_PAIR_CAP + EXTENSION_PAIR_CAP,
            "groups": pairs["group_id"].n_unique(),
            "cross_afdb50_pairs": pairs.height,
            "same_afdb50_pairs": 0,
            "prior_draw": source_file(marker),
        },
    )


def uniref_shard(
    run: Path,
    source: Path,
    bucket: int,
    threads: int,
    row_group_limit: int | None = None,
) -> None:
    output = run / "data/train" / f"mlm-{bucket:03d}.parquet"
    if output.is_file():
        return
    sources = sorted(source.glob("train-*.parquet"))
    if not sources:
        raise FileNotFoundError(f"No UniRef50 training files at {source}")
    # Stripe across the complete source, then take one out of every 32 row
    # groups in each selected file. Each job processes a disjoint phase.
    phase, stripe = divmod(bucket, UNIREF_STRIPES)
    inputs = []
    for source_file_path in sources[stripe::UNIREF_STRIPES]:
        parquet = pq.ParquetFile(source_file_path)
        row_groups = list(
            range(phase, parquet.num_row_groups, UNIREF_ROW_GROUP_STRIDE)
        )[:row_group_limit]
        if not row_groups:
            continue
        inputs.append({**source_file(source_file_path), "row_groups": row_groups})
    if not inputs:
        raise ValueError(f"No rows for UniRef50 bucket {bucket}")
    publish_uniref_groups(run / "data/panels", output, inputs, threads)


def publish_uniref_groups(
    panel_folder: Path,
    output: Path,
    inputs: list[dict],
    threads: int,
    lineage: dict | None = None,
) -> None:
    pieces = [
        pl.from_arrow(
            pq.ParquetFile(item["path"]).read_row_groups(
                item["row_groups"], columns=["name", "text"]
            )
        )
        for item in inputs
    ]
    raw = (
        pl.concat(pieces)
        .rename({"name": "id", "text": "sequence"})
        .with_columns(pl.col("sequence").str.to_uppercase())
        .lazy()
    )
    candidates = (
        valid_sequences(raw)
        .filter(pl.col("id").str.len_bytes() > 0)
        .sort("id")
        .unique(subset=["sequence"], maintain_order=True)
        .with_columns(pl.col("sequence").str.len_bytes().alias("length"))
        .collect()
    )
    print(
        f"UniRef50 {output.stem}: {candidates.height:,} sampled sequences", flush=True
    )
    filtered, stats = screen(candidates, panel_folder, threads)
    heldout = pl.col("sequence").hash(seed=SEED + 5) % 1024 == 0
    metadata = {
        **stats,
        "inputs": inputs,
        "polars": pl.__version__,
        "seed": SEED,
        **(lineage or {}),
    }
    publish(
        filtered.filter(heldout),
        output.parent.parent / "dev" / output.name,
        metadata,
    )
    publish(filtered.filter(~heldout), output, metadata)


def audit_draw(run: Path) -> None:
    root = run / "data"
    protected, panel_sha = verify_panel(root / "panels")
    pair_files = sorted((root / "train").glob("pairs-*.parquet"))
    mlm_files = sorted((root / "train").glob("mlm-*.parquet"))
    if not pair_files or not mlm_files:
        raise ValueError("Audit requires screened shards from both training sources")
    for path in [*pair_files, *mlm_files]:
        meta = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if meta["protected_sha256"] != panel_sha or meta["sha256"] != sha:
            raise ValueError(f"Shard failed the panel or output checksum: {path}")
        if meta["rows"] != pq.ParquetFile(path).metadata.num_rows:
            raise ValueError(f"Shard changed row count: {path}")

    extension_files = [p for p in pair_files if p.name.startswith("pairs-cross-")]
    original_files = [p for p in pair_files if p not in extension_files]
    original_pairs = pl.scan_parquet(original_files)
    pairs = pl.scan_parquet(pair_files)
    mlm = pl.scan_parquet(mlm_files)
    dev_groups = (
        pl.scan_parquet(root / "dev/pairs-dev.parquet").select("group_id").unique()
    )
    protected_ids = (
        pl.scan_parquet(root / "panels/members.parquet").select("sequence_id").unique()
    )
    with protected.open() as handle:
        protected_sequences = pl.LazyFrame(
            {
                "sequence": [
                    line.rstrip("\n") for line in handle if not line.startswith(">")
                ]
            }
        )
    members = pl.concat(
        pairs.select("group_id", pl.col(side).alias("sequence_id"))
        for side in ("id_a", "id_b")
    )
    checks = {
        "overlapping_afdb_train_dev_groups": pairs.select("group_id")
        .unique()
        .join(dev_groups, on="group_id", how="semi")
        .select(pl.len()),
        "protected_exact_afdb_members": members.join(
            protected_ids, on="sequence_id", how="semi"
        ).select(pl.len()),
        "protected_exact_uniref_sequences": mlm.join(
            protected_sequences, on="sequence", how="semi"
        ).select(pl.len()),
        "duplicate_afdb_pairs": pairs.select(pl.len() - pl.col("pair_id").n_unique()),
        "reused_afdb_group_members": members.select(
            pl.len() - pl.struct("group_id", "sequence_id").n_unique()
        ),
        "afdb_groups_exceeding_cap": original_pairs.group_by("group_id")
        .len()
        .filter(pl.col("len") > ORIGINAL_PAIR_CAP)
        .select(pl.len()),
    }
    extension = pl.scan_parquet(extension_files) if extension_files else None
    if extension is not None:
        checks["afdb_extension_groups_exceeding_cap"] = (
            extension.group_by("group_id")
            .len()
            .filter(pl.col("len") > EXTENSION_PAIR_CAP)
            .select(pl.len())
        )
        checks["afdb_extension_same_or_missing_clusters"] = extension.filter(
            (pl.col("afdb50_a") == pl.col("afdb50_b")).fill_null(True)
            | (pl.col("afdb50_a").str.len_bytes() == 0)
            | (pl.col("afdb50_b").str.len_bytes() == 0)
        ).select(pl.len())
    failures = {
        name: query.collect(engine="streaming").item() for name, query in checks.items()
    }
    if any(failures.values()):
        raise ValueError(f"Screened-draw audit failed: {failures}")

    pair_lengths = [
        pl.col(c).str.len_bytes().cast(pl.UInt64).clip(upper_bound=510)
        for c in ("sequence_a", "sequence_b")
    ]
    pair_summary = (
        pairs.select(
            pl.len().alias("pairs"),
            pl.col("group_id").n_unique().alias("groups"),
            (pl.col("afdb50_a") != pl.col("afdb50_b"))
            .mean()
            .alias("cross_afdb50_fraction"),
            pl.col("length").median().alias("max_member_length_median"),
            (pl.col("length") > 510).mean().alias("fraction_pairs_above_510_residues"),
            pl.sum_horizontal(*pair_lengths).sum().alias("residues_at_510_cap"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    mlm_summary = (
        mlm.select(
            pl.len().alias("rows"),
            pl.col("sequence").n_unique().alias("unique_sequences"),
            pl.col("length").median().alias("length_median"),
            (pl.col("length") > 510)
            .mean()
            .alias("fraction_sequences_above_510_residues"),
            pl.col("length")
            .cast(pl.UInt64)
            .clip(upper_bound=510)
            .sum()
            .alias("residues_at_510_cap"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if extension is not None:
        pair_summary["cross_extension"] = {
            "shards": len(extension_files),
            "pairs": extension.select(pl.len()).collect().item(),
            **incremental_cluster_edges(extension, original_pairs),
        }
    initial = sum(not p.name.startswith("pairs-r") for p in original_files)
    expansion = sum(1 for _ in (root / "train").glob("afdb-expanded-*.json"))
    audit = {
        "protected_sha256": panel_sha,
        "checks": failures,
        "afdb": {
            **pair_summary,
            "initial_shards": initial,
            "expanded_parts": expansion,
            "expanded_shards": len(original_files) - initial,
        },
        "uniref50": {**mlm_summary, "shards": len(mlm_files)},
        "ordered_pair_shards": [p.name for p in pair_files],
        "ordered_mlm_shards": [p.name for p in mlm_files],
    }
    atomic_json(root / "draw_audit.json", audit)
    print(json.dumps({k: audit[k] for k in ("checks", "afdb", "uniref50")}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--afdb", type=Path, default=AFDB)
    parser.add_argument("--uniref", type=Path, default=UNIREF)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bucket", type=int)
    parser.add_argument("--part", type=int, choices=range(PAIR_PARTS))
    parser.add_argument(
        "operation",
        choices=(
            "partition",
            "panels",
            "dev",
            "pairs",
            "expand",
            "extend",
            "mlm",
            "mlm-smoke",
            "audit",
        ),
    )
    args = parser.parse_args()
    run = args.run
    match args.operation:
        case "partition":
            partition_afdb(args.afdb, run)
        case "panels":
            make_panels(run / "data/external_panels", pinned_panel_sources())
        case "dev":
            pair_shard(run, AFDB_BUCKETS, None, args.threads)
            sources = pinned_panel_sources()
            sources["afdb_relations", "dev"] = (
                run / "data/dev/pairs-dev.parquet",
                ("sequence_a", "sequence_b"),
            )
            make_panels(run / "data/panels", sources)
        case "pairs" | "expand" | "extend":
            if args.bucket is None or not 0 <= args.bucket < AFDB_BUCKETS:
                parser.error(
                    f"{args.operation} requires a bucket from 0 through {AFDB_BUCKETS - 1}"
                )
            parts = range(PAIR_PARTS) if args.part is None else (args.part,)
            prepare = {
                "pairs": pair_shard,
                "expand": expanded_afdb_shard,
                "extend": cross_extension_shard,
            }[args.operation]
            for part in parts:
                prepare(run, args.bucket, part, args.threads)
        case "audit":
            audit_draw(run)
        case "mlm-smoke":
            uniref_shard(run, args.uniref, 32, args.threads, row_group_limit=3)
        case "mlm":
            if (
                args.bucket is None
                or not 0 <= args.bucket < UNIREF_STRIPES * UNIREF_ROW_GROUP_STRIDE
            ):
                parser.error("mlm requires a valid bucket")
            uniref_shard(run, args.uniref, args.bucket, args.threads)


if __name__ == "__main__":
    main()
