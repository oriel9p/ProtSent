#!/usr/bin/env python
"""Filters-off phmmer coverage on SCOPe-40 by E-value cutoff, plus a duplicate-sequence check.

"Every query gets a hit" at E <= 10 can be chance hits. Coverage that means something
counts significant hits only, so we report queries with a non-self hit at E <= 1e-3 and E <= 1e-5,
and how often the best significant hit shares the query's family.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iclr_rebuttal.replay_inputs import read_inputs  # noqa: E402
OUT = ROOT / "results/iclr_rebuttal/phmmer"


def main() -> int:
    import pyhmmer
    from pyhmmer.easel import Alphabet, DigitalSequenceBlock

    from hmmer_baseline import _digitize

    meta = read_inputs()
    seqs, fam = meta["seqs"]["scope"], np.asarray(meta["labels"]["scope_family"])
    n = len(seqs)
    dup = sum(c - 1 for c in Counter(seqs).values() if c > 1)
    ab = Alphabet.amino()
    dig = _digitize(seqs, ab)
    best = np.full(n, np.inf)
    best_same_fam = np.zeros(n, bool)
    for q, top in enumerate(pyhmmer.hmmer.phmmer(dig, DigitalSequenceBlock(ab, dig), cpus=32, E=10.0,
                                                 F1=1.0, F2=1.0, F3=1.0, bias_filter=False)):
        hits = [(int(h.name if isinstance(h.name, str) else h.name.decode()), h.evalue) for h in top]
        hits = [(t, e) for t, e in hits if t != q]
        if hits:
            t, e = min(hits, key=lambda x: x[1])
            best[q], best_same_fam[q] = e, fam[t] == fam[q]
    uniq, cnt = np.unique(fam, return_counts=True)
    el = np.array([dict(zip(uniq, cnt))[f] > 1 for f in fam])
    res = {"exact_duplicate_sequences": int(dup), "n_queries": n, "n_eligible": int(el.sum())}
    for cut in (10.0, 1e-3, 1e-5):
        hit = best <= cut
        res[f"E<={cut:g}"] = {"queries_with_hit": int(hit.sum()), "no_hit_frac_all": float(1 - hit.mean()),
                              "no_hit_frac_eligible": float(1 - hit[el].mean()),
                              "best_hit_same_family_frac": float(best_same_fam[hit].mean()) if hit.any() else None}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
