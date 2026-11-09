#!/usr/bin/env python
"""E5: every embedding arm paired against filters-off phmmer, plus a hybrid ranking.

Hybrid = phmmer's hits in bitscore order, then the rest of the gallery in the
embedding's cosine order. Uses the uncapped phmmer ranking (all hits kept).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bootstrap_ci import boot_ci, per_query_metrics  # noqa: E402

EMB = ROOT / "results/iclr_rebuttal/embeddings"
PH = ROOT / "results/iclr_rebuttal/phmmer"
ARMS = ["esm2_35m", "protsent_35m", "esm2_150m", "protsent_150m", "esmc_300m", "ismc_300m", "protsent_esmc_300m"]
K = ("hit1", "hit10", "hit30", "ap")


def main() -> int:
    meta = json.loads((EMB / "inputs.json").read_text())
    fam = np.asarray(meta["labels"]["scope_family"])
    n = len(fam)
    res = {}
    for tag in ("strict", "all", "cap300"):
        ph = np.load(PH / f"phmmer_filters_off_{tag}.npz")
        rk = np.load(PH / "phmmer_filters_off_all.npz")["ranking"]  # hit order for the hybrid
        el = ph["eligible"]
        nhit = ph["n_hit"]
        out = {"phmmer": {k: float(ph[k][el].mean()) for k in K}}
        for a in ARMS:
            f = EMB / a / "scope.npy"
            if not f.exists():
                continue
            x = np.load(f)
            e = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
            s = e @ e.T
            np.fill_diagonal(s, -np.inf)
            emb_rank = np.argsort(-s, axis=1)[:, :-1]
            m = per_query_metrics(emb_rank, fam)
            hyb = np.zeros_like(emb_rank)
            for q in range(n):
                h = rk[q][: nhit[q]]
                h = h[h != q]
                rest = emb_rank[q][~np.isin(emb_rank[q], h)]
                hyb[q] = np.concatenate([h, rest])[: n - 1]
            mh = per_query_metrics(hyb, fam)
            row = {"model": {k: float(m[k][el].mean()) for k in K},
                   "hybrid": {k: float(mh[k][el].mean()) for k in K}}
            for name, mm in (("model_minus_phmmer", m), ("hybrid_minus_phmmer", mh)):
                row[name] = {}
                for k in K:
                    d, lo, hi = boot_ci(mm[k][el] - ph[k][el])
                    row[name][k] = {"delta": d, "lo": lo, "hi": hi}
            d, lo, hi = boot_ci(mh["ap"][el] - m["ap"][el])
            row["hybrid_minus_model_ap"] = {"delta": d, "lo": lo, "hi": hi}
            out[a] = row
        res[tag] = out
    (PH / "paired.json").write_text(json.dumps(res, indent=2))
    for a, r in res["strict"].items():
        if a == "phmmer":
            print("phmmer", {k: round(v, 4) for k, v in r.items()})
            continue
        print(a, "model-phmmer", {k: f"{v['delta']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}]" for k, v in r["model_minus_phmmer"].items()})
        print(a, "hybrid", {k: round(v, 4) for k, v in r["hybrid"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
