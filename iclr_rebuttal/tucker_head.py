#!/usr/bin/env python
"""E8: ProtTucker recipe (frozen backbone + 2-layer head, CATH triplets) on our backbones.

Wraps ProtBench/train_cath_tucker_head.py unchanged and adds two things it lacks:
per-query CATH correctness (for paired tests) and SCOPe-40 retrieval through the
trained head. Gate arm: ESM-1b, published ProtTucker(ESM-1b) H 70 vs raw 57.

Run with a sibling ProtBench checkout or set PROTBENCH_DIR:
    python iclr_rebuttal/tucker_head.py --arm esm1b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ICLR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ICLR))
from iclr_rebuttal.replay_inputs import MODEL_DIR, PROTBENCH, read_inputs  # noqa: E402
from bootstrap_ci import per_query_metrics  # noqa: E402

# The external trainer imports its own benchmark suite and sequence cache.
sys.path.insert(0, str(PROTBENCH))
import train_cath_tucker_head as tch  # noqa: E402
from cath_levels import LEVELS, nearest_neighbour, score_levels  # noqa: E402

OUT = ICLR / "results/iclr_rebuttal/tucker"
ARMS = {
    "esm1b": "facebook/esm1b_t33_650M_UR50S",
    "esm2_35m": "/storage/models/ESM2-35M",
    "esm2_150m": "Synthyra/ESM2-150M",
    "protsent_35m": str(MODEL_DIR / "protsent_esm2_35m_v3/final"),
    "protsent_150m": str(MODEL_DIR / "protsent_esm2_150m_v2/final"),
}


def scope_metrics(x: np.ndarray, fam: np.ndarray) -> dict:
    e = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    s = e @ e.T
    np.fill_diagonal(s, -np.inf)
    return per_query_metrics(np.argsort(-s, axis=1)[:, :-1], fam)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    model = ARMS[a.arm]
    os.chdir(PROTBENCH)  # ProtBench resolves its sequence embedding cache relative to cwd
    meta = read_inputs()
    data = tch.load_splits_with_labels()
    for split in ("lookup", "test"):
        key = f"cath_{split}"
        if (data[split]["seqs"] != meta["seqs"][key] or
                any(list(data[split]["labels"][lv]) != meta["labels"][key][lv] for lv in LEVELS)):
            raise ValueError(f"ProtBench CATH {split} differs from the archived rows or labels")
    scope_seqs, fam = meta["seqs"]["scope"], np.asarray(meta["labels"]["scope_family"])

    x = {k: tch.embed_split(model, data[k]["seqs"], 256, 1024) for k in ("train", "val", "lookup", "test")}
    xs = tch.embed_split(model, scope_seqs, 256, 1024)
    head, best_val, raw_val = tch.train_head(
        x["train"], data["train"]["labels"], x["val"], data["val"]["labels"],
        epochs=200, batch_size=256, lr=1e-3, patience=20, device="cuda", seed=a.seed)
    with torch.no_grad():
        z = {k: head(torch.from_numpy(np.ascontiguousarray(v, np.float32)).cuda()).cpu().numpy()
             for k, v in {**x, "scope": xs}.items()}

    res = {"model": model, "raw_val_h": raw_val, "best_val_h": best_val}
    perq = {}
    for name, q, lk, sc in (("raw", x["test"], x["lookup"], xs), ("tucker", z["test"], z["lookup"], z["scope"])):
        nn = nearest_neighbour(q, lk)
        lv = score_levels(data["test"]["labels"], data["lookup"]["labels"], nn, n_boot=1000)
        res[f"cath_{name}"] = {k: round(100 * lv[k]["accuracy"], 1) for k in LEVELS}
        for k in LEVELS:
            perq[f"cath_{name}_{k}"] = (data["lookup"]["labels"][k][nn] == data["test"]["labels"][k]).astype(int)
        m = scope_metrics(sc, fam)
        el = m["eligible"]
        res[f"scope_{name}"] = {k: float(m[k][el].mean()) for k in ("hit1", "hit10", "ap")}
        for k in ("hit1", "hit10", "ap"):
            perq[f"scope_{name}_{k}"] = m[k]
        perq["scope_eligible"] = el
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.arm}.json").write_text(json.dumps(res, indent=2))
    np.savez(OUT / f"{a.arm}_per_query.npz", **perq)
    torch.save(head.state_dict(), OUT / f"{a.arm}_head.pt")
    print(json.dumps(res, indent=2))
    try:
        import mlflow

        mlflow.set_experiment("protsent/iclr-rebuttal")
        with mlflow.start_run(run_name=f"E8_tucker_{a.arm}"):
            mlflow.log_params({"arm": a.arm, "model": model, "seed": a.seed, "recipe": "ProtTucker 2-layer FNN, frozen backbone"})
            mlflow.log_metrics({f"{s}_{k}": v for s in ("cath_raw", "cath_tucker") for k, v in res[s].items()})
            mlflow.log_metrics({f"{s}_{k}": v for s in ("scope_raw", "scope_tucker") for k, v in res[s].items()})
            for t in ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_RESTART_COUNT"):
                import os
                mlflow.set_tag(t.lower(), os.environ.get(t, ""))
    except Exception as e:
        print("mlflow logging failed:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
