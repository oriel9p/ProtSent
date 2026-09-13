# Audited SCOPe retrieval and AFDB/STRING 50% filter

## Bottom line

The original full-set SCOPe comparison is reproducible, but the earlier interim
leakage summary did not answer the requested filtered-subset question. It used
an exclusive identity stratum over five available-source pools. The corrected
analysis instead uses the cumulative filter appropriate to the question:

- search every SCOPe query against AFDB and STRING separately with MMseqs2;
- mark a query contaminated when its maximum identity is at least 50% in either
  source;
- retain only queries clean below 50% against both AFDB and STRING;
- keep the complete 2,207-sequence gallery unchanged and remove self before
  ranking.

Clean-below-50 against both sources is the primary analysis for the requested
AFDB/STRING sensitivity; AFDB-only and STRING-only results are reported as
sensitivity analyses. This is not a complete exact-training-exposure audit:
ProtSent used additional source pools, and the exact sampled-pair manifest is
unavailable.
Filtering only query membership isolates performance on clean evaluation
examples without changing the retrieval task or deleting their relevant gallery
positives. Filtering the gallery as well would answer a different, confounded
question.

## Protocol

MMseqs2 used:

```text
--cov-mode 2 -c 0.8 -e 1e-3 -s 7.5 --max-seqs 1000
```

The threshold is inclusive: a hit at exactly 50% identity excludes the query.
Each source was searched independently, and the maximum hit identity was
retained per query and source. The available released source pools are a proxy
for possible exposure, not proof that a sequence occurred in the exact sampled
training pairs.

This filter addresses incremental overlap with the released ProtSent source
pools. It does not establish whether vanilla ESM-2 encountered related
sequences during its separate UniRef pretraining.

The comparison below uses the traced submitted protocol so it can be compared
with the paper: 1,024-token truncation and the historical pooling
implementation. These are all-query family-retrieval results; singleton-family
queries remain in the denominator and contribute zero to Recall@k, Precision@k,
and AP.

## Full SCOPe results and continuity comparison with the paper

The actual benchmark contains 2,207 unique sequences, used as both queries and
gallery, rather than 100,000 proteins. The pinned submitted code reads the
`family` label. Therefore, the Table 3 continuity result is family retrieval,
even though the paper describes it as superfamily retrieval.

| Scale | Model | Source | R@1 | R@10 | R@30 | MAP |
|---|---|---|---:|---:|---:|---:|
| 150M | Vanilla ESM-2 | Paper | 0.423 | 0.589 | 0.644 | not reported |
| 150M | Vanilla ESM-2 | Reproduced | 0.423652 | 0.590847 | 0.645673 | 0.324941 |
| 150M | ProtSent | Paper | 0.507 | 0.685 | 0.724 | not reported |
| 150M | ProtSent | Reproduced | 0.506570 | 0.685999 | 0.724513 | 0.493204 |
| 35M | Vanilla ESM-2 | Paper | 0.385 | 0.588 | 0.641 | not reported |
| 35M | Vanilla ESM-2 | Reproduced | 0.383326 | 0.584051 | 0.640236 | 0.323538 |
| 35M | ProtSent | Paper | 0.445 | 0.651 | 0.710 | not reported |
| 35M | ProtSent | Reproduced | 0.449479 | 0.652923 | 0.710014 | 0.422545 |

The reproduced values are close to the printed paper values, and the required
150M vanilla historical gate passed, but several cells are not strict
three-decimal matches. They should be shown separately rather than described as
exact reproductions of every printed cell.

## Number of queries remaining after filtering

| Query set | Remaining | Excluded | Family-eligible | Family singleton |
|---|---:|---:|---:|---:|
| Full | 2,207 | 0 | 1,693 | 514 |
| AFDB-clean below 50% | 155 | 2,052 | 102 | 53 |
| STRING-clean below 50% | 514 | 1,693 | 349 | 165 |
| Clean below 50% against both AFDB and STRING | 92 | 2,115 | 57 | 35 |

The source overlap decomposition is: 1,630 queries high-identity to both
sources, 422 high only to AFDB, 63 high only to STRING, and 92 high to neither.
Thus the union-clean count is `2,207 - (1,630 + 422 + 63) = 92`.

## Primary result: clean below 50% against both AFDB and STRING

| Scale | Model | Queries | R@1 | R@10 | R@30 | MAP |
|---|---|---:|---:|---:|---:|---:|
| 150M | Vanilla ESM-2 | 92 | 0.250000 | 0.369565 | 0.413043 | 0.182411 |
| 150M | ProtSent | 92 | 0.250000 | 0.391304 | 0.500000 | 0.248245 |
| 35M | Vanilla ESM-2 | 92 | 0.206522 | 0.358696 | 0.423913 | 0.170782 |
| 35M | ProtSent | 92 | 0.239130 | 0.434783 | 0.532609 | 0.256298 |

For 150M, the R@1 advantage disappears on the strict clean subset: both models
score 0.25. ProtSent remains higher at R@10 by 0.021739, R@30 by 0.086957, and
MAP by 0.065835. A paired 2,000-replicate query bootstrap with seed 42 gives 95% intervals
of [-0.086957, 0.086957] for the R@1 delta, [-0.043478, 0.086957] for R@10,
[0.021739, 0.152174] for R@30, and [0.009440, 0.123172] for MAP.

For 35M, ProtSent is higher by 0.032609 at R@1, 0.076087 at R@10, 0.108696 at
R@30, and 0.085516 in MAP. The corresponding paired 95% intervals are
[-0.054348, 0.119565], [-0.010870, 0.173913], [0.043478, 0.184783], and
[0.026349, 0.149946].

The defensible interpretation is therefore narrower than the full-set result:
after the strict AFDB/STRING filter, evidence for a top-1 gain is absent at
150M and uncertain at 35M, while deeper-ranking performance (R@30 and MAP)
remains higher at both scales. The strict subset is small—92 queries, of which
only 57 have a non-self family positive—so the uncertainty must accompany the
point estimates.

## Source-specific sensitivity analyses

| Query set | Scale | Vanilla R@1 | ProtSent R@1 | Vanilla R@30 | ProtSent R@30 | Vanilla MAP | ProtSent MAP |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFDB-clean, n=155 | 150M | 0.303226 | 0.329032 | 0.477419 | 0.580645 | 0.198538 | 0.319379 |
| AFDB-clean, n=155 | 35M | 0.264516 | 0.296774 | 0.503226 | 0.593548 | 0.203722 | 0.287366 |
| STRING-clean, n=514 | 150M | 0.356031 | 0.400778 | 0.568093 | 0.630350 | 0.274781 | 0.405747 |
| STRING-clean, n=514 | 35M | 0.326848 | 0.381323 | 0.550584 | 0.626459 | 0.251641 | 0.368906 |

These sensitivities are consistent with a ProtSent advantage, but the primary
leakage check remains the stricter requirement of being clean against both
sources.

## Rebuttal-ready wording

“We reproduced the submitted SCOPe family-retrieval comparison on the full
2,207-sequence query/gallery set. We then searched every query separately
against the released AFDB and STRING training-source pools with MMseqs2
(`--cov-mode 2 -c 0.8 -e 1e-3 -s 7.5 --max-seqs 1000`) and removed a query if
either source contained a hit at least 50% identity, while retaining the
complete gallery. This strict filter left 92 queries (57 with a non-self family
positive). At 150M, ProtSent tied vanilla ESM-2 at R@1 (0.250 versus 0.250) but
remained higher at R@30 (0.500 versus 0.413) and MAP (0.248 versus 0.182). At
35M, the corresponding values were 0.239 versus 0.207 at R@1, 0.533 versus
0.424 at R@30, and 0.256 versus 0.171 in MAP. Paired bootstrap intervals include
zero for both R@1 deltas, whereas the R@30 and MAP intervals exclude zero at
both scales. Thus the strict sensitivity analysis does not support a robust
top-1 claim, but it does retain evidence for better deeper retrieval. Because
the released pools lack the exact sampled-pair manifest, this is overlap with
available training-source pools rather than proof of exact checkpoint
exposure.”

## Auditable artifacts

- Machine-readable results:
  `results/rebuttal_2026/tables/scope_afdb_string_filtered_50.csv`
- Machine-readable paired bootstrap:
  `results/rebuttal_2026/tables/scope_afdb_string_filtered_50_bootstrap.csv`
- Per-query, per-source MMseqs maxima:
  `results/rebuttal_2026/mmseqs/scope_overlap/scope_query_identity.parquet`
- Full embeddings and immutable IDs:
  `results/rebuttal_2026/embeddings/`
- Historical and corrected SCOPe gate:
  `results/rebuttal_2026/gates/scope_gate.parquet`
- Run provenance:
  `results/rebuttal_2026/run_manifest.json`
