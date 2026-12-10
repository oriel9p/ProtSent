# ICLR 2027 submission and rebuttal

The [submitted paper](https://openreview.net/pdf?id=1c3pKiIRXP) and [author responses](https://openreview.net/forum?id=1c3pKiIRXP) record what reviewers saw. This directory holds the November rebuttal measurements. The study compares ProtSent-V2-35M, ProtSent-V2-150M and ProtSent-ESMC-300M-V2 against their frozen backbones. Checkpoint locations and training corpora are in the [run inventory](../../RUNS.md).

The later 300M MaxSim experiments use the same checkpoint and archived inputs. See the [post-submission tables](../RESULTS.md#post-submission-300m-maxsim-benchmarks) for the current scores and the [standalone search benchmark](../benchmarks/standalone_mmseqs/README.md) for paired comparisons and replay commands.

Whitening a frozen ESM-2 150M backbone recovers enough of the SCOPe-40 family retrieval gain that the paired Recall@1 interval includes zero. ProtSent still leads its whitened base at 35M and on ESM-C. The comparison uses a held-out Pfam fit and counts the 1,693 queries with a family relative in the gallery. [Paired results under `paired_scope`](analysis/analysis.json)

| Comparison | Saved evidence |
|---|---|
| Pooled embeddings on SCOPe and CATH, whitening, and retrieval outside the query's family | [Summary and paired tests](analysis/analysis.json), [per-query arrays](analysis/per_query.npz), [Pfam fit exclusions](embeddings/pfam_fit_exclude.json) |
| Alignment on SCOPe, scoring only returned hits | [MMseqs2](mmseqs_scope/summary.json), [filters-off phmmer](phmmer/summary.json), [paired model comparisons under `strict`](phmmer/paired.json) |
| phmmer hit coverage at each E-value threshold | [Coverage, with all-query and eligible-query denominators](phmmer/coverage.json) |
| Maximum identity to the released training pools before filtering | [Per-query identities](identity/query_identity.parquet), [pool counts](identity/pool_counts.json), [DMS overlap](identity/dms_overlap.json) |
| Frozen residue MaxSim, with and without whitening | [Per-model scores and per-query arrays](maxsim/) |
| Trained CATH projection head | [Per-arm scores and per-query arrays](tucker/). The ESM-1b control falls short of the published ProtTucker result. |

The ICLR controls come from the A100 worktree at commit `51493cc`. The compact outputs here came from that same worktree. Its full results directory, including raw embeddings, search hits and model heads, is at `sblxa123c:/opt/hpc/ddofer/ProtSent-iclr/results/iclr_rebuttal/`. The analysis used [ProtBench at 5a64de5](https://github.com/ddofer/ProtBench/tree/5a64de5ccc2e05b2bd242d0a49a14981df8cea00) for CATH. The [experiment scripts](../../iclr_rebuttal/) specify the model, data and scoring settings.

To rebuild the current benchmark table from the saved scores on CPU, run `python build_results_table.py` in the repository root. The SCOPe alignment rows come from the strict per-query arrays. The historical NeurIPS tables used a different rule for targets the search did not return.

For a full replay, set `PROTBENCH_DIR` if ProtBench is outside the sibling checkout. Use `PROTSENT_DATA_DIR` and `PROTSENT_MODEL_DIR` to locate the original parquets and checkpoints. Run `python iclr_rebuttal/embed_all.py --inputs_only` to verify the ordered inputs before embedding. The 945 Pfam exclusions index a particular draw of 50,000 domains. From the repository root, create `results/iclr_rebuttal/logs` before submitting a Slurm launcher and select the partition for the intended host.
