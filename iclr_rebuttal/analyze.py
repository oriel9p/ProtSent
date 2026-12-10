#!/usr/bin/env python
"""E1 + E3 + E4 on the E0 embeddings. CPU only.

E1  whitening: raw / centered / full whitening / top-128 whitening, fit on a
    Pfam sample (primary, benchmark-independent), the CATH lookup, or the SCOPe
    gallery itself (transductive). SCOPe retrieval + clustering, CATH 1-NN.
E3  exclusive SCOPe levels: same superfamily / other family (same-family items
    removed from the gallery) and same fold / other superfamily.
E4  CATH per-query paired tests (exact McNemar + paired bootstrap).

Gates: raw rows must reproduce the paper (Table 1 ARI, Table 2 SCOPe, Table 4 CATH).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iclr_rebuttal.replay_inputs import PROTBENCH, pfam_exclusions, read_inputs  # noqa: E402
sys.path.append(str(PROTBENCH))
from bootstrap_ci import boot_ci, per_query_metrics  # noqa: E402
from cath_levels import LEVELS, nearest_neighbour, score_levels  # noqa: E402
from cath_stratify import answerable_mask  # noqa: E402
from embedding_geometry import geometry  # noqa: E402

EMB = ROOT / "results/iclr_rebuttal/embeddings"
OUT = ROOT / "results/iclr_rebuttal/analysis"
PAIRS = [("esm2_35m", "protsent_35m"), ("esm2_150m", "protsent_150m"),
         ("esmc_300m", "protsent_esmc_300m"), ("esmc_300m", "ismc_300m")]
GATE_SCOPE = {"esm2_35m": (0.499, 0.761, 0.421), "protsent_35m": (0.685, 0.922, 0.646),
              "esm2_150m": (0.554, 0.770, 0.424), "protsent_150m": (0.743, 0.937, 0.705),
              "esmc_300m": (0.371, 0.579, 0.221), "ismc_300m": (0.430, 0.659, 0.273),
              "protsent_esmc_300m": (0.797, 0.954, 0.769)}
GATE_CATH_H = {"esm2_650m": 42.7, "esm2_35m": 40.7, "protsent_35m": 56.7, "esm2_150m": 43.3,
               "protsent_150m": 62.7, "esmc_300m": 18.7, "ismc_300m": 25.3}
GATE_ARI = {"esm2_35m": 0.054, "protsent_35m": 0.507}
TOPK = 128


def whitening_matrix(centered: np.ndarray, eps: float = 1e-5, top_k: int | None = None):
    """PCA whitening matrix for row vectors with their training mean subtracted."""
    w, v = np.linalg.eigh(np.cov(centered, rowvar=False))
    w = np.maximum(w, eps)
    if top_k is not None:
        order = np.argsort(w)[::-1][:top_k]
        w, v = w[order], v[:, order]
    return v @ np.diag(1.0 / np.sqrt(w))


def fit_transform(fit: np.ndarray, kind: str, eps: float = 1e-5):
    mu = fit.mean(0, keepdims=True)
    if kind == "centered":
        return lambda x: x - mu
    W = whitening_matrix(fit - mu, eps, TOPK if kind == "top128" else None)
    return lambda x: (x - mu) @ W


def rank_cos(x: np.ndarray) -> np.ndarray:
    e = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    s = e @ e.T
    np.fill_diagonal(s, -np.inf)
    return np.argsort(-s, axis=1)[:, :-1]


def exclusive_metrics(x: np.ndarray, sccs: list[str], level: str) -> dict:
    """Remote-level retrieval with the nearer level removed from the gallery.

    level="superfamily": relevant = same superfamily, other family; same-family
    items are deleted from that query's gallery. level="fold": relevant = same
    fold, other superfamily; same-superfamily items deleted.
    """
    fam = np.asarray(sccs)
    sf = np.asarray([".".join(s.split(".")[:3]) for s in sccs])
    fo = np.asarray([".".join(s.split(".")[:2]) for s in sccs])
    near, far = (fam, sf) if level == "superfamily" else (sf, fo)
    e = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)
    s = e @ e.T
    n = len(sccs)
    out = {k: np.zeros(n) for k in ("hit1", "hit10", "ap")}
    elig = np.zeros(n, bool)
    for q in range(n):
        keep = near != near[q]  # removes self and the nearer level
        rel = (far == far[q]) & keep
        nrel = int(rel.sum())
        if nrel == 0:
            continue
        elig[q] = True
        idx = np.flatnonzero(keep)
        r = rel[idx[np.argsort(-s[q, idx])]]
        out["hit1"][q], out["hit10"][q] = float(r[:1].any()), float(r[:10].any())
        hr = np.flatnonzero(r) + 1
        out["ap"][q] = float(np.sum(np.arange(1, hr.size + 1) / hr) / nrel)
    out["eligible"] = elig
    return out


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    from scipy.stats import binomtest

    b01, b10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(b10, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return {"base_only": b01, "new_only": b10, "p_exact": float(p)}


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    d, lo, hi = boot_ci(b - a)
    return {"delta": d, "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=[
        "esm2_150m", "protsent_150m", "protsent_35m", "esm2_35m",
        "esmc_300m", "protsent_esmc_300m", "esm2_650m"],
        help="Arms to analyze; defaults to the seven complete archived arms.")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    meta = read_inputs()
    lab = meta["labels"]
    fam = np.asarray(lab["scope_family"])
    qlab, llab = lab["cath_test"], lab["cath_lookup"]
    arms = args.arms
    print("arms:", arms)
    load = {a: {s: np.load(EMB / a / f"{s}.npy") for s in meta["seqs"]} for a in arms}

    res, perq = {"scope": {}, "cath": {}, "geometry": {}, "exclusive": {}, "gates": {}}, {}
    exclusions = pfam_exclusions()
    for a in arms:
        X = load[a]
        keep = np.setdiff1d(np.arange(len(X["pfam_fit"])), exclusions)
        fits = {"pfam": X["pfam_fit"][keep], "cathlookup": X["cath_lookup"], "transductive": X["scope"]}
        variants = {"raw": lambda x: x}
        for fname, F in fits.items():
            for kind in ("centered", "full", "top128"):
                variants[f"{kind}@{fname}"] = fit_transform(F, kind)
        for v, f in variants.items():
            m = per_query_metrics(rank_cos(f(X["scope"])), fam)
            el = m["eligible"]
            perq[(a, "scope", v)] = m
            res["scope"][f"{a}|{v}"] = {k: float(m[k][el].mean()) for k in ("hit1", "hit10", "hit30", "ap")}
            if v.endswith("@transductive"):
                continue  # CATH never sees SCOPe-fitted maps
            nn = nearest_neighbour(f(X["cath_test"]), f(X["cath_lookup"]))
            lv = score_levels(qlab, llab, nn, n_boot=1000)
            res["cath"][f"{a}|{v}"] = {k: round(100 * lv[k]["accuracy"], 1) for k in LEVELS}
            pool = {k: np.asarray(llab[k]) for k in LEVELS}
            perq[(a, "cath", v)] = {k: (pool[k][nn] == np.asarray(qlab[k])).astype(int) for k in LEVELS}
        for v in ("raw", "full@pfam", "top128@pfam", "full@transductive"):
            res["geometry"][f"{a}|{v}"] = {k: val for k, val in geometry(variants[v](X["scope"]), list(fam)).items()
                                          if k in ("ari", "nmi", "silhouette")}
        for v in ("raw", "full@pfam", "top128@pfam"):
            for level in ("superfamily", "fold"):
                m = exclusive_metrics(variants[v](X["scope"]), list(fam), level)
                perq[(a, f"excl_{level}", v)] = m
                el = m["eligible"]
                res["exclusive"][f"{a}|{level}|{v}"] = {"n": int(el.sum()), **{k: float(m[k][el].mean()) for k in ("hit1", "hit10", "ap")}}
        g = {}
        if a in GATE_SCOPE:
            got = tuple(round(res["scope"][f"{a}|raw"][k], 3) for k in ("hit1", "hit10", "ap"))
            g["scope"] = {"got": got, "paper": GATE_SCOPE[a], "pass": all(abs(x - y) <= 0.003 for x, y in zip(got, GATE_SCOPE[a]))}
        if a in GATE_CATH_H:
            got = res["cath"][f"{a}|raw"]["cath_h"]
            g["cath_h"] = {"got": got, "paper": GATE_CATH_H[a], "pass": abs(got - GATE_CATH_H[a]) <= 0.7}
        if a in GATE_ARI:
            got = round(res["geometry"][f"{a}|raw"]["ari"], 3)
            g["ari"] = {"got": got, "paper": GATE_ARI[a], "pass": abs(got - GATE_ARI[a]) <= 0.005}
        res["gates"][a] = g
        print(a, json.dumps(g), flush=True)

    # paired contrasts
    ans = {k: answerable_mask(list(qlab[k]), list(llab[k])) for k in LEVELS}
    res["paired_scope"], res["paired_cath"], res["paired_excl"] = {}, {}, {}
    base_variants = ["raw", "centered@pfam", "full@pfam", "top128@pfam", "full@cathlookup",
                     "top128@cathlookup", "full@transductive", "top128@transductive"]
    for b, n in PAIRS:
        if b not in arms or n not in arms:
            continue
        for bv in base_variants:
            for nv in ("raw", bv):
                A, B = perq[(b, "scope", bv)], perq[(n, "scope", nv)]
                el = A["eligible"]
                res["paired_scope"][f"{n}[{nv}] - {b}[{bv}]"] = {k: paired(A[k][el], B[k][el]) for k in ("hit1", "hit10", "ap")}
            if bv.endswith("@transductive"):
                continue
            for nv in ("raw", bv):
                A, B = perq[(b, "cath", bv)], perq[(n, "cath", nv)]
                res["paired_cath"][f"{n}[{nv}] - {b}[{bv}]"] = {
                    k: {"n": int(ans[k].sum()), **mcnemar(A[k][ans[k]], B[k][ans[k]]), **paired(A[k][ans[k]].astype(float), B[k][ans[k]].astype(float))}
                    for k in LEVELS}
        for level in ("superfamily", "fold"):
            for bv in ("raw", "full@pfam", "top128@pfam"):
                A, B = perq[(b, f"excl_{level}", bv)], perq[(n, f"excl_{level}", "raw")]
                el = A["eligible"]
                res["paired_excl"][f"{level}: {n}[raw] - {b}[{bv}]"] = {k: paired(A[k][el], B[k][el]) for k in ("hit1", "hit10", "ap")}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "analysis.json").write_text(json.dumps(res, indent=2, default=float))
    np.savez_compressed(args.out_dir / "per_query.npz", **{"|".join(k) + "|" + m: v for k, d in perq.items() for m, v in d.items()})
    print("wrote", args.out_dir / "analysis.json")
    try:
        import mlflow

        mlflow.set_experiment("protsent/iclr-rebuttal")
        with mlflow.start_run(run_name="E1_E3_E4_analysis"):
            mlflow.log_params({"arms": ",".join(arms), "whiten_eps": 1e-5, "topk": TOPK, "pfam_fit_n": 50000})
            mlflow.log_metrics({f"scope_{k.replace('|', '_').replace('@', '_at_')}_{m}": v
                                for k, d in res["scope"].items() for m, v in d.items()})
            mlflow.log_artifact(str(args.out_dir / "analysis.json"))
    except Exception as e:  # logging must not lose the result
        print("mlflow logging failed:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
