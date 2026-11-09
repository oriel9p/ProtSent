#!/usr/bin/env python
"""Late interaction (frozen MaxSim) on SCOPe-40, raw vs residue-whitened.

Residue vectors come from the same zero-shot multivector encoder as the paper's
MaxSim table. Whitening is fit on residues of 3,000 held-out Pfam domains (the
E0 Pfam sample) and each whitened residue vector is re-normalized, so MaxSim stays
a sum of per-residue cosine maxima. Gate: raw MAP reproduces the paper's MaxSim
table (0.545 / 0.606 / 0.684 / 0.750).

    python iclr_rebuttal/maxsim_whiten.py --arm esm2_35m
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import late_interaction as li  # noqa: E402
from bootstrap_ci import per_query_metrics  # noqa: E402

OUT = ROOT / "results/iclr_rebuttal/maxsim"
ARMS = {
    "esm2_35m": "/storage/models/ESM2-35M",
    "protsent_35m": str(ROOT / "models/protsent_esm2_35m_v3/final"),
    "esm2_150m": "Synthyra/ESM2-150M",
    "protsent_150m": str(ROOT / "models/protsent_esm2_150m_v2/final"),
}
N_FIT = 3000


def maxsim(tokens: list[torch.Tensor], dev: str, chunk: int = 256) -> np.ndarray:
    """All-vs-all sum-of-max cosine-free dot products over the given token vectors."""
    n, d = len(tokens), tokens[0].shape[1]
    L = max(t.shape[0] for t in tokens)
    D = torch.zeros(n, L, d, device=dev)
    M = torch.zeros(n, L, dtype=torch.bool, device=dev)
    for i, t in enumerate(tokens):
        D[i, : len(t)] = t.to(dev)
        M[i, : len(t)] = True
    S = np.zeros((n, n), dtype=np.float32)
    for q in range(n):
        tq = tokens[q].to(dev)
        row = []
        for c in range(0, n, chunk):
            s = torch.einsum("qd,nld->nql", tq, D[c : c + chunk])
            s = s.masked_fill(~M[c : c + chunk, None, :], -1e9)
            row.append(s.max(-1).values.sum(-1))
        S[q] = torch.cat(row).float().cpu().numpy()
    return S


def metrics(S: np.ndarray, fam: np.ndarray) -> dict:
    S = S.astype(np.float64).copy()
    np.fill_diagonal(S, -np.inf)
    return per_query_metrics(np.argsort(-S, axis=1, kind="stable")[:, :-1], fam)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    a = ap.parse_args()
    meta = json.loads((ROOT / "results/iclr_rebuttal/embeddings/inputs.json").read_text())
    seqs, fam = meta["seqs"]["scope"], np.asarray(meta["labels"]["scope_family"])
    excl = set(json.loads((ROOT / "results/iclr_rebuttal/embeddings/pfam_fit_exclude.json").read_text())["idx"])
    fit_seqs = [s for i, s in enumerate(meta["seqs"]["pfam_fit"]) if i not in excl][:N_FIT]
    dev = "cuda"
    mve, _ = li.build_multivector_encoder(ARMS[a.arm], proj_dim=0, max_seq_length=1024, device=dev)
    enc = lambda s: [torch.as_tensor(np.asarray(t), dtype=torch.float32)
                     for t in mve.encode_document(list(s), batch_size=64, show_progress_bar=False,
                                                  convert_to_numpy=True)]
    tok, fit = enc(seqs), torch.cat(enc(fit_seqs))
    norms = torch.cat(tok).norm(dim=1)
    print(a.arm, "residues", sum(len(t) for t in tok), "fit residues", len(fit),
          "token norm mean", float(norms.mean()), flush=True)

    mu = fit.mean(0, keepdim=True)
    w, v = torch.linalg.eigh(torch.cov((fit - mu).T.double()))
    W = (v @ torch.diag(1.0 / torch.sqrt(torch.clamp(w, min=1e-5)))).float()
    unit = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    variants = {"raw": tok, "raw_unit": [unit(t) for t in tok],
                "whitened": [unit((t - mu) @ W) for t in tok]}
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, t in variants.items():
        m = metrics(maxsim(t, dev), fam)
        el = m["eligible"]
        res[name] = {k: float(m[k][el].mean()) for k in ("hit1", "hit10", "ap")}
        np.savez(OUT / f"{a.arm}_{name}.npz", **m)
        print(a.arm, name, res[name], flush=True)
    (OUT / f"{a.arm}.json").write_text(json.dumps(res, indent=2))
    try:
        import os

        import mlflow

        mlflow.set_experiment("protsent/iclr-rebuttal")
        with mlflow.start_run(run_name=f"maxsim_whiten_{a.arm}"):
            mlflow.log_params({"arm": a.arm, "fit_domains": N_FIT, "eps": 1e-5})
            mlflow.log_metrics({f"{v}_{k}": x for v, d in res.items() for k, x in d.items()})
            mlflow.set_tags({t.lower(): os.environ.get(t, "") for t in ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_RESTART_COUNT")})
    except Exception as e:
        print("mlflow logging failed:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
