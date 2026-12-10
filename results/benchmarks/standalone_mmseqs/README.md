# Standalone ProtSent versus MMseqs2

ProtSent-ESMC-300M retrieved the correct SCOPe-40 family first for **82.2%** of eligible queries. Its raw pooled vectors select 30 candidates. For each candidate, the model finds the closest target residue to each query residue and sums their cosine similarities (MaxSim). Whitening the residue vectors on held-out Pfam domains raised mean average precision (MAP) to **0.798**. Indexed GPU MMseqs2 reached **73.9%** family R@1 on the same gallery. The model's paired lead was **8.3 percentage points** (95% interval 6.3 to 10.3). [Whitening results](whitening.json) · [Indexed MMseqs2 scores and timings](mmseqs_timing.json)

In post-submission ProtBench tests, the same reranker raised fold-classification accuracy from 69.8% to 74.2% on the combined TAPE holdouts. It reduced solubility AUC and temperature-stability accuracy. [ProtBench results and paired intervals](protbench_300m/README.md)

| Method | Family R@1 | Family MAP |
|---|---:|---:|
| MMseqs2, published single-pass settings, strict scoring | 65.6% | 0.404 |
| MMseqs2, three iterations, prefilter enabled | 64.7% | 0.492 |
| MMseqs2, single pass, every pair aligned | 73.8% | 0.574 |
| MMseqs2, three iterations, every pair aligned | 72.3% | 0.627 |
| MMseqs2-GPU, indexed single pass | 73.9% | 0.553 |
| ProtSent-V2-35M, pooled | 68.5% | 0.645 |
| ProtSent-V2-150M, pooled | 74.2% | 0.704 |
| ProtSent-V2-150M, Pfam-whitened residue MaxSim, full gallery | 79.7% | 0.773 |
| ProtSent-ESMC-300M, pooled | 79.5% | 0.768 |
| ProtSent-ESMC-300M, own top 30 reranked by raw residue MaxSim | 81.5% | 0.793 |
| ProtSent-ESMC-300M, own top 30 reranked by Pfam-whitened residue MaxSim | **82.2%** | **0.798** |

The gallery contains 2,207 domains. Family scores average over 1,693 queries with a non-self family relative. The all-pairs searches each returned all 4,868,642 directed non-self alignments. The three-iteration searches built profiles from the same gallery. The reranker used the raw 300M checkpoint, with padding and boundary tokens excluded from MaxSim. Four sequences exceeded the archived limit of 1,022 residues.

## Comparison with the paper

Table 2 of the paper reports 79.7% family R@1 and 0.769 MAP for pooled ProtSent-ESMC-300M. Against the archived pooled replay of the same checkpoint, whitened FP16 MaxSim gains **2.66 percentage points of R@1** (95% paired interval 1.36 to 3.96) and **0.029 MAP** (0.024 to 0.035). The paper's MaxSim table covers 35M and 150M, with 0.750 family MAP for raw residue scoring at 150M. Against the stronger archived 150M run with exhaustive whitened MaxSim, 300M at depth 30 gains 0.024 MAP (0.015 to 0.034). That comparison holds the gallery and query set fixed and changes both backbone and scoring. [Paper Table 2 and Appendix H](https://arxiv.org/html/2605.06830v2) · [Pooled replay](../../iclr_rebuttal/analysis/per_query.npz) · [150M whitened replay](../../iclr_rebuttal/maxsim/protsent_150m_whitened.npz)

The paper's CATH table reports 62.7% superfamily accuracy for pooled ProtSent-150M. The 300M reranker reaches 78.0%. The table has no fine-tuned 300M row, so the paired control is the archived 300M checkpoint with the same cosine shortlist. It reached 72.0% before reranking. [Paper Table 4](https://arxiv.org/html/2605.06830v2#S5.T4) · [CATH per-query results](cath_rerank.json)

## Matched 300M backbones

Each ESM-C checkpoint retrieved its own top 30 with raw pooled cosine. We encoded residues from that checkpoint and fit its whitening transform on the same 3,000 filtered Pfam domains. Each model used the same SCOPe queries, scoring code and shortlist depth. [Matched evaluation](matched_300m.py) · [Per-query results](matched_300m_per_query.npz)

| Checkpoint | Pooled family MAP | Raw MaxSim family MAP | Whitened MaxSim family MAP | Whitened MaxSim remote MAP |
|---|---:|---:|---:|---:|
| Frozen ESM-C-300M | 0.221 | 0.294 | 0.321 | 0.169 |
| ISM-C-300M | 0.273 | 0.353 | 0.379 | 0.243 |
| ProtSent-ESMC-300M | 0.768 | 0.793 | **0.798** | **0.616** |

Giving all three rerankers the exact same ProtSent shortlist reduces the gap. ProtSent still leads whitened frozen ESM-C by 0.050 family MAP (95% paired interval 0.041 to 0.059) and ISM-C by 0.084 (0.073 to 0.094). Most of the end-to-end advantage comes from retrieving better candidates, and the residue embeddings add a separate gain once candidates are fixed. Use a separate Python process per checkpoint because their FastPLMs runtime versions differ. [Paired results](matched_300m.json)

## Where whitening helps

We varied the pooled shortlist and the residue scorer independently at a fixed depth of 30. Pooled whitening used 49,055 Pfam domains. Residue whitening used 3,000 domains remaining after the archived identity exclusions. MaxSim used unit-length vectors before and after whitening. For remote superfamily retrieval, we removed all same-family targets before selecting candidates. This left 1,660 queries with an eligible target. [Experiment](whitening_300m.py) · [Per-query results](whitening_per_query.npz)

| Pooled shortlist | Residue scorer | Family R@1 | Family MAP | Other-family superfamily R@1 | Other-family superfamily MAP |
|---|---|---:|---:|---:|---:|
| Raw | Raw | 81.5% | 0.793 | 82.0% | 0.610 |
| Raw | Whitened | 82.2% | **0.798** | **83.3%** | **0.616** |
| Whitened | Raw | 81.4% | 0.784 | 81.7% | 0.551 |
| Whitened | Whitened | 82.2% | 0.791 | 83.3% | 0.561 |

On raw shortlists, residue whitening improved family MAP by 0.0052 (95% interval 0.0027 to 0.0077) and remote R@1 by 1.3 points (0.4 to 2.2). The family R@1 interval for residue whitening alone included zero. Whitening the shortlist as well cost 0.055 remote MAP. With 10 candidates, raw pooling and whitened MaxSim reached 82.0% family R@1 and 83.0% remote R@1. The top-hit differences from 30 candidates were unresolved. Reranking 30 improved MAP on both tasks. [Paired contrasts](whitening.json)

## Speed and storage

Cache the raw pooled vector and 960-dimensional whitened residue vectors per target. Use FP16 storage for the residues and FP32 for the sum of MaxSim scores. Across 343,212 gallery residues, the FP16 cache occupied 659 MB. It produced the same top-hit correctness as FP32 for every eligible query on both tasks. MAP differed by less than 0.00001. Warm A100 scoring for all 2,207 top-30 lists took 0.205 s with FP16 and 0.630 s with FP32, including packing. Reducing the cache to 128 principal components cut it to 88 MB and scoring to 0.197 s, but cost 3.1 points of other-family superfamily R@1. [Cache sizes, repeat timings and paired accuracy](whitening.json)

At one million proteins averaging 300 residues, a full-width FP16 cache takes 576 GB before index overhead. Keep the pooled index resident and fetch only the shortlisted proteins' residues. An approximate pooled index at this scale needs a check of its top-30 recall against exact cosine. SCOPe timings use a resident gallery with 2,207 domains.

**Warm query latency.** On one A100, ProtSent took a median **17.9 ms** for a 133-residue query from tokenization through ranked IDs, with model and gallery already loaded. Across 101 queries spanning the observed lengths, p95 was 25.8 ms. Indexed MMseqs2-GPU took **53.6 ms** for the same query using a resident GPU server. That measures the CLI search with a prepared query database and excludes TSV export. For a batch of 2,207 queries, MMseqs2-GPU searched in **2.36 s**. ProtSent reranked the cached shortlists in **0.20 s**. [Model timing](rerank_timing.json) · [MMseqs2 timing](mmseqs_timing.json) · [MMseqs2-GPU methods](https://www.nature.com/articles/s41592-025-02819-8)

**Batch encoding.** With the gallery and whitening transform held fixed, BF16 query encoding cut the time for 2,207 domains from **16.70 to 3.78 s** on an A100. These times include packing the query residues and checking their pooled vectors against the archive. The paired intervals for family R@1 and MAP both include zero. Individual top-hit correctness changed for two eligible queries. The median for the fixed 133-residue query stayed near 19 ms in this run. [Precision benchmark](encoder_precision.json) · [Replay script](encoder_precision.py)

Packing target residues contiguously also sped up the original FP32 reranker. On the same 66,210 candidate pairs, its warm A100 time fell from 1.73 to 0.64 s, with identical candidate ordering. The corresponding B300 times were 0.79 and 0.27 s. [Timing harness](time_rerank_300m.py)

## Where the models differ

**Transfer to CATH-EAT.** We applied the fixed raw-cosine top 30 and the same Pfam residue transform to a separate 69,605-domain gallery. Full-width whitened MaxSim identified the correct homologous superfamily for **117 of 150** answerable queries (78.0%). Pooled cosine got 108 right (72.0%), a paired gain of 6.0 points (1.3 to 10.7). The archived Euclidean baseline got 106 right. Full-width FP16 and FP32 produced identical correctness on all 150 queries. Raw-residue MaxSim got 115 right, so the incremental benefit of whitening alone was unresolved on CATH. The archived single-pass MMseqs2 baseline got 52 right. [CATH MMseqs2 protocol](../cath_eat/mmseqs_baseline.json) The 128-dimensional FP16 cache got 111 right. The correct superfamily appeared in the top 30 for 130 queries; improving the shortlist is necessary to recover the remaining 20. [Transfer script](cath_rerank.py) · [Predictions and paired results](cath_rerank.json)

- On the 1,042 queries with a strong single-pass MMseqs2 hit (E-value at most 10⁻⁵), pooled 300M reached 81.5% family R@1, raw residue reranking reached 83.5%, and whitened FP16 reached 83.7%. MMseqs2 reached 85.2%. The whitened-model difference was −1.5 points (95% interval −3.3 to +0.2). On the other 651 queries the whitened model reached 79.7% and MMseqs2 reached 34.3%. The E-value defines the evaluation subgroup. ProtSent ranks every query by the same rule.
- Among the 240 queries below 90% identity to every audited Pfam, AFDB and STRING source pool before filtering, pooled 300M reached 77.5% family R@1 and the published single-pass MMseqs2 search reached 65.0%. Only eight queries fell below 40% by this criterion. The original training sets underwent further filtering. [Source-pool audit](../../iclr_rebuttal/identity/pool_counts.json)
- With same-family targets removed before ranking, pooled 300M reached 79.3% superfamily R@1. The three-iteration all-pairs MMseqs2 search reached 48.9%. Pfam-whitened frozen ESM-2-650M reached 83.7%. Its paired difference from the whitened-residue 300M reranker included zero for both R@1 and MAP. [ICLR remote retrieval results](../../iclr_rebuttal/analysis/analysis.json)

## Next training comparison

**Compact MaxSim pilot.** We froze the 300M backbone and trained a 128-dimensional residue projection for 400 steps on pairs from different Pfam families within the same clan. There were 2,903 domains from 562 clans. The domains passed the archived SCOPe and CATH query identity exclusions and were separate from the whitening fit. Each contrastive batch drew twelve distinct clans. We kept the raw pooled shortlist and MaxSim evaluation fixed.

Training raised other-family superfamily MAP from 0.599 to 0.604 (+0.0053, paired 95% interval +0.0036 to +0.0071) compared with the same 128-dimensional PCA initialization. Family MAP was unresolved. Full-width whitened FP16 still reached 0.616 remote MAP and 0.798 family MAP. Keep full width for accuracy. The compact head is useful when residue storage requires 128 dimensions. [Training script](train_compact_maxsim.py) · [Paired results](compact_maxsim.json)

ProtoCol is the closest published sequence-only method. It trains a 128-dimensional residue projection and uses MaxSim. Its SCOPe results use a different superfamily split and gallery. The authors provide training code, with no linked trained checkpoint for a direct comparison. For multidomain proteins, DCTdomain searches compact per-domain fingerprints. Only eight eligible queries here exceed 512 residues. [ProtoCol paper](https://arxiv.org/html/2605.29158v1) · [ProtoCol implementation](https://github.com/gabriellecohn/ProtoCol) · [DCTdomain paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11529836/)

**Local matches.** To retain one-vector search, train the pooled 300M encoder to predict the score gap its residue scorer assigns to two candidates. Generate candidate lists and teacher scores on training families, normalize the summed MaxSim score by query length, and use Sentence Transformers’ existing margin regression loss with cosine similarity. Compare this continuation with the current loss from the same checkpoint and at the same token budget. Choose settings on training-side validation. On an independent family-disjoint evaluation, report paired family R@1 and MAP against both the original encoder and all-pairs MMseqs2, including the strong-alignment subgroup. [MarginMSELoss](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#marginmseloss)

**Remote matches.** Test the positive-pair sampler separately. The AFDB export sorts by AFDB50 sequence cluster. The sampler closes its buffer whenever the Foldseek structural group changes. Across 135.4 million upstream rows, only 0.029% of expected positives at the 300M run's sampling budget cross AFDB50 clusters, although 79% of pair slots have a partner in another AFDB50 cluster within the same Foldseek group. The launcher records fragmentation in the filtered run. Its input parquet was unavailable on the two checked servers, so the fractions above refer to the upstream file. Hold anchors, group frequency, length distribution and pair count fixed. Change the partner's sequence cluster where possible. Score superfamily retrieval after removing same-family targets. [Export](../../../data_prep.py#L1032) · [Sampler](../../../protein_pipeline.py#L2132) · [Training run](../../../train_esmc_300m_v2.sh#L13)

## Reproduce the comparison

Run from the root of this checkout on a GPU that can read the [full ICLR data archive](../../iclr_rebuttal/README.md). Export `PROTSENT_ICLR_ARCHIVE` with the path to the archive's `results/iclr_rebuttal` directory and `PROTBENCH_DIR` with the path to the ProtBench checkout. The first command below records the fit-domain digest and saves the mean and projection. For inference, exclude boundary tokens, normalize each residue, apply the saved transform, normalize again, and store the resulting vector in FP16. Apply the same transform to incoming queries. [Transform reader](residue_whitening.py)

```bash
bench=results/benchmarks/standalone_mmseqs
work=$(mktemp -d)
python "$bench/whitening_300m.py" --out "$work" --save-residue-transform "$work/transform.npz"
python "$bench/cath_rerank.py" --residue-transform "$work/transform.npz" > "$work/cath.json"
```

Run `python "$bench/rerank_300m.py"` on a GPU with the checkpoint available to reproduce the raw-residue reranker. It prints the per-query scores and checks that the pooled vectors match the archived 300M vectors.

If the weights have moved, set `PROTSENT_MODEL_DIR` to the directory containing `protsent_esmc_300m_v2/final`. To time the selected configuration, run `python "$bench/time_rerank_300m.py" --transform "$work/transform.npz" --out "$work/timing.json"`. For indexed MMseqs2, run `python "$bench/mmseqs_timing.py" --gpu > "$work/mmseqs.json"` from an allocation with eight CPU threads and one compatible GPU. Omit `--gpu` for the CPU search.

Run `python "$bench/encoder_precision.py" --out "$work/precision.json"` to compare FP32 and BF16 query encoding on the same gallery.

To compare the three 300M checkpoints, run the following. Each invocation loads one FastPLMs runtime.

```bash
for arm in esmc_300m ismc_300m protsent_esmc_300m; do
  python "$bench/matched_300m.py" --arm "$arm" --out "$work/matched"
done
python "$bench/matched_300m.py" --out "$work/matched"
```

Run `python "$bench/train_compact_maxsim.py" --out "$work/compact"` to replay the head training. Pass `--pfam` if the original Pfam parquet has moved.

The following command reproduces the single-pass all-pairs search. Use `--num-iterations 3` for iterative profiles. For the three-iteration prefiltered run, omit `--prefilter-mode` and use `-s 7.5 -e 10`. The original single-pass run used `--max-seqs 300`. The MMseqs2 revision and exact all-pairs options are in [comparison.json](comparison.json). [MMseqs2 user guide](https://www.mmseqs.com/latest/userguide.pdf#page=23)

```bash
fasta="$PROTSENT_ICLR_ARCHIVE/mmseqs_scope/scope.fasta"
work=$(mktemp -d)
mmseqs easy-search "$fasta" "$fasta" "$work/hits.tsv" "$work/search" \
  --prefilter-mode 2 -e 1e9 --max-seqs 2207 --threads 8 \
  --num-iterations 1 --format-output query,target,evalue,bits
```

Rank distinct non-self targets by ascending E-value, descending bitscore and ascending target index. Only returned alignments get credit. The additional other-family comparisons discard same-family targets before scoring. The [three-iteration prefiltered hits](three_iteration_hits.tsv.gz), [prefiltered scores](three_iteration_per_query.npz) and [all-pairs scores](full_gallery_per_query.npz) use the archived query order.

From the repository root, the following reproduces the headline paired R@1 comparison against indexed GPU MMseqs2 and the paired gain over the 300M pooled replay. Each result gives the mean difference and the lower and upper bounds from 10,000 query-bootstrap replicates.

```python
from pathlib import Path
import numpy as np
from bootstrap_ci import boot_ci

folder = Path("results/benchmarks/standalone_mmseqs")
with np.load(folder / "whitening_per_query.npz") as scores, \
     np.load(folder / "indexed_mmseqs_per_query.npz") as mm:
    eligible = scores["family|eligible"]
    model = scores["family|raw|white_fp16|30|hit1"].astype(float)[eligible]
    print("vs indexed GPU MMseqs2", boot_ci(model - mm["gpu|hit1"][eligible]))
    print("vs pooled 300M", boot_ci(model - scores["family|raw|pooled|hit1"][eligible]))
```
