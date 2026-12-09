#!/usr/bin/env python
"""E5: filters-off phmmer on SCOPe-40 all-vs-all, keeping per-query hits.

Same configuration as the paper's Table 2 row (F1=F2=F3=1.0, no bias filter,
E=10; commit c195db8), but the per-query ranking is saved so every model can be
paired against it.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iclr_rebuttal.replay_inputs import read_inputs  # noqa: E402
OUT = ROOT / "results/iclr_rebuttal/phmmer"


def main() -> int:
    import pyhmmer
    from pyhmmer.easel import Alphabet, DigitalSequenceBlock

    from bootstrap_ci import per_query_metrics
    from hmmer_baseline import _digitize

    meta = read_inputs()
    seqs, fam = meta["seqs"]["scope"], np.asarray(meta["labels"]["scope_family"])
    n = len(seqs)
    ab = Alphabet.amino()
    dig = _digitize(seqs, ab)
    block = DigitalSequenceBlock(ab, dig)
    t0 = time.time()
    hits = {}
    for q, top in enumerate(pyhmmer.hmmer.phmmer(dig, block, cpus=32, E=10.0,
                                                 F1=1.0, F2=1.0, F3=1.0, bias_filter=False)):
        s = sorted(((int(h.name if isinstance(h.name, str) else h.name.decode()), float(h.score))
                    for h in top), key=lambda x: -x[1])
        hits[q] = [t for t, _ in s if t != q]
    secs = time.time() - t0
    n_hit = np.array([len(hits.get(q, [])) for q in range(n)])
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"seconds": secs, "no_hit_queries": int((n_hit == 0).sum()),
               "paper_gate": {"hit1": 0.7525, "hit10": 0.8978, "ap": 0.6067}}
    # The tail order of unretrieved items moves AP; the paper's hmmer_baseline kept 300 hits.
    for cap in (300, None):
        ranking = np.zeros((n, n - 1), dtype=np.int32)
        for q in range(n):
            r = hits.get(q, [])[:cap]
            seen = set(r)
            ranking[q] = np.array(r + [t for t in range(n) if t != q and t not in seen])[: n - 1]
        m = per_query_metrics(ranking, fam)
        el = m["eligible"]
        tag = f"cap{cap}" if cap else "all"
        np.savez(OUT / f"phmmer_filters_off_{tag}.npz", ranking=ranking, n_hit=n_hit, **m)
        summary[tag] = {k: float(m[k][el].mean()) for k in m if k != "eligible"}
        summary[tag]["eligible_no_hit"] = int((n_hit[el] == 0).sum())
    # Strict scoring: only real hits count; positives phmmer never returned are misses
    # (the index-order tail above lands real positives inside the top 30 for short hit lists).
    uniq, cnt = np.unique(fam, return_counts=True)
    size = dict(zip(uniq.tolist(), cnt.tolist()))
    strict = {k: np.zeros(n) for k in ("hit1", "hit10", "hit30", "ap")}
    for q in range(n):
        nrel = size[fam[q]] - 1
        if nrel <= 0:
            continue
        rel = fam[np.asarray(hits.get(q, []), dtype=int)] == fam[q] if hits.get(q) else np.zeros(0, bool)
        for k, c in (("hit1", 1), ("hit10", 10), ("hit30", 30)):
            strict[k][q] = float(rel[:c].any())
        hr = np.flatnonzero(rel) + 1
        strict["ap"][q] = float(np.sum(np.arange(1, hr.size + 1) / hr) / nrel) if hr.size else 0.0
    el = strict["eligible"] = np.array([size[f] > 1 for f in fam])
    np.savez(OUT / "phmmer_filters_off_strict.npz", n_hit=n_hit, **strict)
    summary["strict"] = {k: float(strict[k][el].mean()) for k in ("hit1", "hit10", "hit30", "ap")}
    summary["eligible_with_lt30_hits"] = int((n_hit[el] < 30).sum())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
