#!/usr/bin/env python
"""E2 + E6 + E9: identity of benchmark queries to the released training pools, and pool counts.

E9  per pool: rows, unique sequences (and, for STRING, unique unordered pairs).
E2  MMseqs2 SCOPe-40 (2,207) + CATH test219 (219) queries vs each pool. Identity
    = fident * qcov (identity over the query's full length; the paper's
    definition), max over hits; no hit -> 0. Permissive search so the low tail
    survives. Gate: SCOPe median ~0.908, 164 eligible queries below 0.4.
E6  DMS wild types (unique sentence_1 of dms_cosent) vs SCOPe-40 and CATH test.

The pools are the released parquets (pre-decontamination rows), so identities
are an upper bound on identity to the dc40 corpus actually trained on.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iclr_rebuttal.replay_inputs import DATA, read_inputs  # noqa: E402
OUT = ROOT / "results/iclr_rebuttal/identity"
MMSEQS = os.environ.get("MMSEQS") or shutil.which("mmseqs") or "/storage/users/ddofer/software/mmseqs/bin/mmseqs"
THREADS = "48"
FMT = "query,target,fident,alnlen,qlen,tlen,qstart,qend,evalue,bits"


def write_fasta(seqs, path: Path) -> None:
    with open(path, "w") as fh:
        for i, s in enumerate(seqs):
            fh.write(f">{i}\n{s}\n")


def search(work: Path, q: Path, t: Path, tsv: Path, extra=()) -> None:
    if tsv.exists():
        return
    tmp = work / f"tmp_{tsv.stem}"
    partial = tsv.with_suffix(f".{os.getpid()}.part")
    cmd = [MMSEQS, "easy-search", str(q), str(t), str(partial), str(tmp),
           "--format-output", FMT, "-s", "7.5", "-e", "10", "--min-seq-id", "0", "-c", "0",
           "--max-seqs", "1000", "--threads", THREADS, *extra]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        partial.replace(tsv)
    finally:
        partial.unlink(missing_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)


def max_identity(tsv: Path, n: int) -> np.ndarray:
    df = pl.read_csv(tsv, separator="\t", has_header=False, new_columns=FMT.split(","))
    df = df.with_columns(((pl.col("qend") - pl.col("qstart") + 1) / pl.col("qlen") * pl.col("fident")).alias("ident"))
    best = df.group_by("query").agg(pl.col("ident").max())
    out = np.zeros(n)
    out[best["query"].to_numpy()] = best["ident"].to_numpy()
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # FASTAs and MMseqs scratch belong to this invocation alone. Completed hit tables remain in OUT.
    scratch_root = Path(os.environ.get("ICLR_SCRATCH", DATA.parent / "tmp"))
    scratch_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="iclr-identity-", dir=scratch_root) as scratch:
        return run(Path(scratch))


def run(work: Path) -> int:
    meta = read_inputs()
    queries = meta["seqs"]["scope"] + meta["seqs"]["cath_test"]
    n_scope = len(meta["seqs"]["scope"])
    qfa = work / "queries.fasta"
    write_fasta(queries, qfa)

    counts = {}
    pools = {
        "pfam": ("pfam_sorted.parquet", ["sequence"]),
        "afdb": ("afdb_sorted.parquet", ["sequence"]),
        "string": ("stringdb_train.parquet", ["seq1", "seq2"]),
    }
    for name, (fn, cols) in pools.items():
        fa = work / f"{name}.fasta"
        lf = pl.scan_parquet(DATA / fn)
        c = {"rows": lf.select(pl.len()).collect().item()}
        uniq = pl.concat([lf.select(pl.col(x).alias("s")) for x in cols]).unique().collect(engine="streaming")["s"]
        c["unique_sequences"] = len(uniq)
        if name == "string":
            c["unique_unordered_pairs"] = (lf.select(pl.min_horizontal("seq1", "seq2").hash().alias("a"),
                                                     pl.max_horizontal("seq1", "seq2").hash().alias("b"))
                                           .unique().select(pl.len()).collect(engine="streaming").item())
        if name == "pfam":
            c["unique_families"] = lf.select(pl.col("family_id").n_unique()).collect().item()
            c["unique_group_ids"] = lf.select(pl.col("group_id").n_unique()).collect().item()
        counts[name] = c
        print(name, c, flush=True)
        if not fa.exists():
            (pl.DataFrame({"s": uniq})
             .select((pl.lit(">") + pl.int_range(pl.len()).cast(pl.String) + pl.lit("\n") + pl.col("s")).alias("x"))
             .write_csv(fa, include_header=False, quote_style="never"))
        del uniq
        search(work, qfa, fa, OUT / f"hits_{name}.tsv")
    (OUT / "pool_counts.json").write_text(json.dumps(counts, indent=2))

    ident = {name: max_identity(OUT / f"hits_{name}.tsv", len(queries)) for name in pools}
    ident["union"] = np.max(np.stack([ident[k] for k in pools]), axis=0)
    tab = pl.DataFrame({"set": ["scope"] * n_scope + ["cath"] * (len(queries) - n_scope),
                        "idx": list(range(n_scope)) + list(range(len(queries) - n_scope)),
                        **{f"ident_{k}": v for k, v in ident.items()}})
    tab.write_parquet(OUT / "query_identity.parquet")

    # E6: DMS wild types vs the two structural benchmarks
    wt = (pl.scan_parquet(DATA / "dms_cosent.parquet").select("sentence_1").unique().collect()["sentence_1"].to_list())
    write_fasta(wt, work / "dms_wt.fasta")
    write_fasta(meta["seqs"]["scope"], work / "scope.fasta")
    write_fasta(meta["seqs"]["cath_test"], work / "cath_test.fasta")
    e6 = {"n_dms_wild_types": len(wt)}
    for bench in ("scope", "cath_test"):
        tsv = OUT / f"dms_vs_{bench}.tsv"
        search(work, work / f"{bench}.fasta", work / "dms_wt.fasta", tsv)  # benchmark as query: identity over the benchmark sequence
        n = len(meta["seqs"][bench])
        mi = max_identity(tsv, n)
        e6[bench] = {"n": n, **{f"queries_ge_{t}": int((mi >= t).sum()) for t in (0.3, 0.4, 0.5, 0.7, 0.9)}}
    (OUT / "dms_overlap.json").write_text(json.dumps(e6, indent=2))
    print(json.dumps(e6, indent=2))

    sc = ident["union"][:n_scope]
    print("SCOPe union identity median", float(np.median(sc)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
