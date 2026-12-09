#!/usr/bin/env python
"""MMseqs2 (-s 7.5 -e 10 --max-seqs 300, the paper's flags) on SCOPe-40, scored strictly.

Only returned hits count. The paper's row appended unretrieved targets in index
order, which scored them as hits for queries with short hit lists.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from iclr_rebuttal.replay_inputs import read_inputs  # noqa: E402
OUT = ROOT / "results/iclr_rebuttal/mmseqs_scope"
MMSEQS = os.environ.get("MMSEQS") or shutil.which("mmseqs") or "/storage/users/ddofer/software/mmseqs/bin/mmseqs"


def strict_metrics(hits: dict[int, list[int]], fam: np.ndarray) -> dict[str, np.ndarray]:
    n = len(fam)
    uniq, cnt = np.unique(fam, return_counts=True)
    size = dict(zip(uniq.tolist(), cnt.tolist()))
    out = {k: np.zeros(n) for k in ("hit1", "hit10", "hit30", "ap")}
    for q in range(n):
        nrel = size[fam[q]] - 1
        h = hits.get(q, [])
        if nrel <= 0 or not h:
            continue
        rel = fam[np.asarray(h)] == fam[q]
        for k, c in (("hit1", 1), ("hit10", 10), ("hit30", 30)):
            out[k][q] = float(rel[:c].any())
        hr = np.flatnonzero(rel) + 1
        out["ap"][q] = float(np.sum(np.arange(1, hr.size + 1) / hr) / nrel) if hr.size else 0.0
    out["eligible"] = np.array([size[f] > 1 for f in fam])
    return out


def main() -> int:
    meta = read_inputs()
    seqs, fam = meta["seqs"]["scope"], np.asarray(meta["labels"]["scope_family"])
    OUT.mkdir(parents=True, exist_ok=True)
    fa, tsv, tmp = OUT / "scope.fasta", OUT / "hits.tsv", OUT / "tmp"
    fa.write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(seqs)))
    subprocess.run([MMSEQS, "easy-search", str(fa), str(fa), str(tsv), str(tmp), "-s", "7.5", "-e", "10",
                    "--max-seqs", "300", "--threads", "16", "--format-output", "query,target,evalue,bits"],
                   check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(tmp, ignore_errors=True)
    rows = [l.split("\t") for l in tsv.read_text().splitlines()]
    best: dict[int, dict[int, tuple[float, float]]] = {}
    for q, t, e, b in rows:
        q, t = int(q), int(t)
        if q == t:
            continue
        cur = best.setdefault(q, {}).get(t)
        key = (float(e), -float(b))
        if cur is None or key < cur:
            best[q][t] = key
    hits = {q: [t for t, _ in sorted(d.items(), key=lambda kv: (kv[1], kv[0]))] for q, d in best.items()}
    m = strict_metrics(hits, fam)
    el = m["eligible"]
    np.savez(OUT / "mmseqs_strict.npz", **m)
    s = {k: float(m[k][el].mean()) for k in ("hit1", "hit10", "hit30", "ap")}
    s["eligible_no_hit"] = int(sum(1 for q in np.flatnonzero(el) if q not in hits))
    s["paper_row"] = {"hit1": 0.656, "hit10": 0.740, "ap": 0.410}
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
