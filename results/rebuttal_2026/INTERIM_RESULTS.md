# ProtSent NeurIPS rebuttal: interim results

This document reports only analyses that had completed their validation gates by
26 July 2026. It intentionally excludes partial frozen-probe outputs, held-out
DMS analyses, paired bootstrap intervals, and LoRA/PEFT results. Those stages
have not produced complete, auditable comparison tables.

> **SCOPe leakage-analysis correction (26 July 2026):** the original version of
> this interim note summarized an exclusive identity stratum over five
> available-source pools. That was not the requested cumulative 50% filter
> against AFDB or STRING. The corrected, independently audited query-only
> analysis is in `SCOPE_AFDB_STRING_50_RESULTS.md`; its machine-readable output
> is `tables/scope_afdb_string_filtered_50.csv`. The primary union-clean subset
> contains 92 queries. At 150M, ProtSent ties vanilla at R@1 on this subset
> (0.250 versus 0.250), while R@30 and MAP remain higher (0.500 versus 0.413 and
> 0.248 versus 0.182).

## Executive summary

The completed matched SCOPe experiment supports the central claim that ProtSent
post-training improves structural retrieval at both model scales. Under the
corrected paper-specified protocol, ProtSent improves every reported family- and
superfamily-level retrieval metric relative to the corresponding vanilla ESM-2
checkpoint. The effect is present for both 150M and 35M models, with particularly
large gains in mean average precision (MAP). Geometry analyses are consistent
with stronger global class recovery and hierarchical organization, although the
class-balanced alignment metric becomes worse. The geometric effect should
therefore be described as improved separation and hierarchy—not uniformly
tighter clustering for every family.

The MMseqs analyses also show that clean identity-filtered subsets are very
small when SCOPe and Bernett PPI are searched against the available
training-source pools. This is important context rather than proof of checkpoint
exposure: the released source dataset is only a conservative proxy and does not
contain the exact sampled-pair manifest used for ProtSent training.

## SCOPe protocol validation

The historical vanilla ESM-2 150M reproduction gate passed. With 1,024-token
truncation, historical special-token pooling, FP32 model inference, batch size
64, and A100 TF32 behavior, all-query family recall was 0.423652 at rank 1,
0.590847 at rank 10, and 0.645673 at rank 30. These values reproduce the traced
historical targets within the required rounding tolerance. This gate establishes
continuity with the submitted evaluation before interpreting the corrected
protocol.

The primary corrected analysis truncates to 512 residues, averages residue
representations only, excludes padding and every special token, and stores FP32
embeddings. Retrieval uses the complete fixed gallery of 2,207 unique SCOPe
sequences and removes self matches before ranking. At the family level, 1,693
queries have at least one non-self gallery positive and 514 are singletons. At
the superfamily level, 2,020 queries are eligible and 187 are singletons. The
table below reports all-query results, which retain singleton queries for
continuity; singleton average precision is zero in this population.

### Corrected SCOPe family retrieval

| Scale | Model | R@1 | R@10 | R@30 | MAP |
|---|---|---:|---:|---:|---:|
| 150M | Vanilla ESM-2 | 0.423199 | 0.591754 | 0.647032 | 0.325219 |
| 150M | ProtSent | 0.508836 | 0.685999 | 0.724513 | 0.493991 |
| 35M | Vanilla ESM-2 | 0.383779 | 0.583145 | 0.641142 | 0.323651 |
| 35M | ProtSent | 0.448573 | 0.652469 | 0.709560 | 0.422080 |

At 150M, ProtSent increases family R@1 by 0.085637, R@10 by
0.094246, R@30 by 0.077481, and MAP by 0.168772. At 35M, the
corresponding absolute gains are 0.064794, 0.069325, 0.068419, and
0.098428. The matched improvements at both scales make model size an unlikely
explanation for the effect.

### Corrected SCOPe superfamily retrieval

| Scale | Model | R@1 | R@10 | R@30 | MAP |
|---|---|---:|---:|---:|---:|
| 150M | Vanilla ESM-2 | 0.666516 | 0.795197 | 0.837789 | 0.327982 |
| 150M | ProtSent | 0.780245 | 0.860444 | 0.883099 | 0.622658 |
| 35M | Vanilla ESM-2 | 0.638876 | 0.772542 | 0.825555 | 0.364964 |
| 35M | ProtSent | 0.726325 | 0.826914 | 0.874037 | 0.579255 |

At 150M, ProtSent increases superfamily R@1 by 0.113729 and MAP by
0.294676. At 35M, the corresponding gains are 0.087449 and
0.214292. The large MAP changes indicate that the gain is not confined to the
first retrieved neighbor; relevant proteins tend to move upward throughout the
ranking.

## SCOPe representation geometry

All geometry computations use L2-normalized embeddings. Silhouette is computed
with cosine distance, NMI and ARI are means over ten MiniBatchKMeans seeds, the
intra/inter ratio uses 200,000 uniformly sampled non-self pairs, and hierarchy
correlations relate embedding distance to shared SCOPe prefix depth.

| Scale | Model | Family silhouette | Family NMI | Family ARI | Intra/inter | Same-fold hierarchy rho |
|---|---|---:|---:|---:|---:|---:|
| 150M | Vanilla ESM-2 | -0.147629 | 0.852378 | 0.164687 | 0.701118 | -0.247028 |
| 150M | ProtSent | 0.038828 | 0.893254 | 0.312921 | 0.417540 | -0.561205 |
| 35M | Vanilla ESM-2 | -0.142370 | 0.851880 | 0.154676 | 0.627799 | -0.299018 |
| 35M | ProtSent | -0.043907 | 0.880165 | 0.269515 | 0.477553 | -0.560151 |

ProtSent improves family silhouette, NMI, and ARI at both scales and reduces
the instance-weighted intra/inter-class distance ratio. Distance also tracks
SCOPe hierarchy more strongly: within the same fold, Spearman rho changes from
-0.247 to -0.561 at 150M and from -0.299 to -0.560 at 35M. Because greater
shared hierarchy depth should correspond to shorter distance, the stronger
negative correlation is the expected direction.

The geometry result is not uniformly favorable. Family class-balanced alignment,
where each non-singleton family receives equal weight, changes from 0.096835 to
0.268892 at 150M and from 0.118461 to 0.390384 at 35M; lower is better for this
metric. Thus the evidence supports improved global separation, cluster recovery,
and hierarchical ordering, but not the stronger claim that post-training makes
every family internally tighter. Rare and small families may behave differently
from the instance-weighted average.

## MMseqs SCOPe retrieval baseline

The sequence-search baseline removes self hits completely and ranks remaining
hits by ascending E-value, descending bitscore, and target identifier. Absent
hits count as retrieval failures.

| Label level | Population | Queries | R@1 | R@10 | R@30 | MAP |
|---|---|---:|---:|---:|---:|---:|
| Family | All | 2,207 | 0.353874 | 0.385591 | 0.385591 | 0.179510 |
| Family | Eligible | 1,693 | 0.461311 | 0.502658 | 0.502658 | 0.234009 |
| Superfamily | All | 2,207 | 0.440870 | 0.440870 | 0.440870 | 0.099756 |
| Superfamily | Eligible | 2,020 | 0.481683 | 0.481683 | 0.481683 | 0.108991 |

Under the same all-query convention, every corrected ProtSent model result in
the two preceding retrieval tables exceeds this MMseqs baseline. This comparison
is informative about the evaluated search configuration, but it is not a claim
against optimized or profile-based MMseqs workflows.

## Overlap with available training-source pools

The five-source union below is retained as broader context only. It is not the
primary answer to the AFDB/STRING 50% sensitivity question. For that analysis,
the correct primary rule is cumulative: exclude a query if AFDB **or** STRING
has a hit at 50% identity or greater. This leaves 92 of 2,207 queries; see
`SCOPE_AFDB_STRING_50_RESULTS.md` for matched model results and uncertainty.

The leakage search used `--cov-mode 2 -c 0.8 -e 1e-3 -s 7.5
--max-seqs 1000` and queried each source separately. The union retains the
maximum-identity hit per query across Pfam, AFDB, STRING, DMS, and the local
Pfam hard-negative pool.

For SCOPe, 2,131 of 2,207 queries (96.56%) have an available-source hit at
70% identity or greater. A further 41 fall in [50%,70%), 17 fall in
[30%,50%), and only 18 (0.82%) have no detectable hit; there are no union
queries in the detected-below-30% stratum. Consequently, a strict no-hit SCOPe
sensitivity analysis has only 18 queries and cannot provide a precise
stand-alone performance estimate.

For Bernett PPI, the test set contains 3,022 unique proteins. Of these, 2,776
(91.86%) have a detectable STRING endpoint hit and 2,465 (81.57%) have a hit
at 50% identity or greater. Among 52,048 test pairs, 51,434 (98.82%) are in
the exclusive at-least-50% stratum. Only 299 pairs (0.57%) have both partners
clean below 40%, and 614 pairs (1.18%) have both partners clean below 50%.
The already-fitted full-data probes will eventually be evaluated on these
subsets without retraining, but those model scores are not yet available.

These overlap values must be described as overlap with available
training-source pools, not demonstrated checkpoint leakage. The released
dataset does not contain the exact sampled rows or pairs used for training and
its source row counts differ from the model-card description. The high overlap
also partly reflects the breadth and redundancy of protein databases. Exact
exposure claims require the original source hashes, sampled-pair manifest, and
training run configuration.

## Current limitations and unavailable results

The 23-task frozen kNN, logistic-regression/Ridge, few-shot, robustness, and
paired-bootstrap tables are incomplete. The latest resume attempt stopped on a
legacy Bernett few-shot manifest whose provenance schema predates the current
task-scoped manifest. The partial predictions are not being summarized because
the four matched model cells did not all reach their atomic completion gate.
Held-out DMS distance–fitness analysis and all eight LoRA/PEFT task/model cells
remain downstream and have not run to completion. No claims about EC,
cross-task medians, uncertainty intervals, identity-stratified PPI performance,
DMS, or LoRA should be made from the current artifacts.

The EC implementation itself has been corrected to a 585-output multilabel
problem with fixed label ordering and macro-F1 evaluation. This is a protocol
correction, not yet an empirical EC result.

## Rebuttal-ready interim wording

“We reproduced the submitted vanilla ESM-2 150M SCOPe family retrieval values
before applying a corrected residue-only pooling protocol. With a fixed
2,207-sequence gallery and self matches removed, ProtSent improved all-query
family R@1 from 0.423 to 0.509 at 150M and from 0.384 to 0.449 at 35M.
Superfamily R@1 improved from 0.667 to 0.780 and from 0.639 to 0.726,
respectively. MAP gains were larger, indicating that improvements extend beyond
the first neighbor. Geometry analyses likewise showed higher silhouette,
NMI, and ARI and stronger correspondence between embedding distance and SCOPe
hierarchy. However, class-balanced alignment worsened, so we interpret the
change as improved global separation and hierarchical organization rather than
uniform tightening of every family. Searches against available training-source
pools showed extensive sequence overlap, but these pools are only a proxy for
training exposure because the released data lack the exact sampled-pair
manifest.” 

## Artifact locations

| Artifact | Location |
|---|---|
| Complete matched SCOPe retrieval and geometry rows | `results/rebuttal_2026/gates/scope_gate.parquet` |
| Audited AFDB/STRING 50% SCOPe report | `results/rebuttal_2026/SCOPE_AFDB_STRING_50_RESULTS.md` |
| Audited AFDB/STRING 50% model table | `results/rebuttal_2026/tables/scope_afdb_string_filtered_50.csv` |
| Audited AFDB/STRING 50% paired bootstrap | `results/rebuttal_2026/tables/scope_afdb_string_filtered_50_bootstrap.csv` |
| SCOPe embeddings for both protocols and four models | `results/rebuttal_2026/embeddings/` |
| Source-attributed SCOPe overlap | `results/rebuttal_2026/mmseqs/scope_overlap/scope_query_identity.parquet` |
| MMseqs SCOPe metrics | `results/rebuttal_2026/mmseqs/scope_baseline/metrics.parquet` |
| MMseqs SCOPe neighbor rankings | `results/rebuttal_2026/mmseqs/scope_baseline/rankings.parquet` |
| Bernett protein overlap | `results/rebuttal_2026/mmseqs/ppi_overlap/ppi_protein_identity.parquet` |
| Bernett pair strata and cumulative clean subsets | `results/rebuttal_2026/mmseqs/ppi_overlap/ppi_pair_subsets.parquet` |
| Reproducibility manifest | `results/rebuttal_2026/run_manifest.json` |
| Current orchestrator state | `results/rebuttal_2026/lora/orchestrator/status.json` |

The canonical final CSV tables and `rebuttal_summary.md` do not yet exist. This
interim document should be replaced by those outputs only after the full
analysis and audit gates complete.
