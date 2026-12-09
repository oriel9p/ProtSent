#!/usr/bin/env python
"""E0: pooled embeddings for SCOPe-40, CATH lookup/test and a Pfam whitening-fit sample.

Uses the suite's own load_model/embed_sequences (the path behind the paper's
Table 2) at the 1,024-residue cap. One arm per call; each split is written as
its own .npy and skipped if present, so a requeued job resumes.

    python iclr_rebuttal/embed_all.py --arm esm2_35m
"""
from __future__ import annotations

import argparse
import json
import os
from tempfile import NamedTemporaryFile
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iclr_rebuttal.replay_inputs import DATA, MODEL_DIR, PROTBENCH, read_inputs, validate_inputs  # noqa: E402
OUT = ROOT / "results/iclr_rebuttal/embeddings"
ARMS = {
    "esm2_35m": "/storage/models/ESM2-35M",
    "protsent_35m": str(MODEL_DIR / "protsent_esm2_35m_v3/final"),
    "esm2_150m": "Synthyra/ESM2-150M",
    "protsent_150m": str(MODEL_DIR / "protsent_esm2_150m_v2/final"),
    "esmc_300m": "Synthyra/ESMplusplus_small",
    "ismc_300m": "/storage/models/ISM-C-300M",
    "protsent_esmc_300m": "/storage/users/ddofer/protsent_models/protsent_esmc_300m_v2/final",
    "esm2_650m": "facebook/esm2_t33_650M_UR50D",
}
PFAM_N, PFAM_SEED = 50_000, 0


def inputs() -> dict[str, list[str]]:
    """Every split's sequences, plus id/label sidecars written once."""
    meta = OUT / "inputs.json"
    if meta.exists():
        return read_inputs()["seqs"]
    from datasets import load_dataset

    scope = load_dataset("tattabio/scope40_test", split="train")
    sys.path.append(str(PROTBENCH))
    from cath_levels import DATASET, DATASET_REVISION, LEVELS, LOOKUP_SPLIT, QUERY_SPLIT

    cath = load_dataset(DATASET, revision=DATASET_REVISION)
    lk, q = cath[LOOKUP_SPLIT], cath[QUERY_SPLIT]

    import polars as pl

    pf = (pl.scan_parquet(DATA / "pfam_sorted.parquet")
          .select("sequence").collect()
          .sample(n=PFAM_N, seed=PFAM_SEED)["sequence"].to_list())
    seqs = {
        "scope": list(scope["sequence"]),
        "cath_lookup": list(lk["sequence"]),
        "cath_test": list(q["sequence"]),
        "pfam_fit": pf,
    }
    labels = {
        "scope_id": list(scope["id"]), "scope_family": list(scope["family"]),
        "cath_lookup": {lv: list(lk[lv]) for lv in LEVELS},
        "cath_test": {lv: list(q[lv]) for lv in LEVELS},
        "cath_test_id": list(q["id"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    payload = validate_inputs({"seqs": seqs, "labels": labels})
    # Array tasks can build identical inputs concurrently. Publish a complete file.
    with NamedTemporaryFile("w", dir=OUT, delete=False) as fh:
        json.dump(payload, fh)
    os.replace(fh.name, meta)
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--inputs_only", action="store_true")
    ap.add_argument("--splits", nargs="+", choices=["scope", "cath_lookup", "cath_test", "pfam_fit"],
                    help="Embed only these splits; the default is all four.")
    a = ap.parse_args()

    if not a.arm and not a.inputs_only:
        ap.error("--arm is required to generate embeddings")
    seqs = inputs()
    if a.inputs_only:
        return 0
    out = OUT / a.arm
    out.mkdir(parents=True, exist_ok=True)
    todo = []
    for split in a.splits or seqs:
        path = out / f"{split}.npy"
        if not path.exists():
            todo.append(split)
        else:
            cached = np.load(path, mmap_mode="r")
            if cached.ndim != 2 or cached.shape[0] != len(seqs[split]) or cached.dtype != np.float32:
                raise ValueError(f"Unexpected cached embedding shape or type: {path}")
    if not todo:
        print("all splits present")
        return 0
    from protein_benchmark_suite import embed_sequences, load_model

    obj, is_sbert, dev = load_model(ARMS[a.arm], device="cuda")
    for split in todo:
        x = np.asarray(embed_sequences(obj, is_sbert, seqs[split], dev,
                                       batch_size=a.batch_size, max_length=1024), dtype=np.float32)
        assert x.shape[0] == len(seqs[split]) and np.isfinite(x).all(), (split, x.shape)
        with NamedTemporaryFile(dir=out, delete=False) as fh:
            np.save(fh, x)
        os.replace(fh.name, out / f"{split}.npy")
        print(a.arm, split, x.shape, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
