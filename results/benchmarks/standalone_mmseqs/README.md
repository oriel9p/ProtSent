# Standalone ProtSent versus MMseqs2

ProtSent-ESMC-300M retrieved the correct SCOPe-40 family first for **81.5%** of eligible queries using one checkpoint. Its pooled vectors select 30 candidates. For each candidate, the model finds the closest residue vector to each query residue and sums those similarities (MaxSim). MMseqs2 reached **73.8%** when it aligned every query to every target. The paired difference was **7.7 percentage points** (95% interval 5.7 to 9.7). Resampling whole families gave an interval of 5.1 to 10.4 points. [Inference code](rerank_300m.py) · [Per-query model scores](rerank_300m.json) · [Paired comparisons](comparison.json)

| Method | Family R@1 | Family MAP |
|---|---:|---:|
| MMseqs2, published single-pass settings, strict scoring | 65.6% | 0.404 |
| MMseqs2, three iterations, prefilter enabled | 64.7% | 0.492 |
| MMseqs2, single pass, every pair aligned | 73.8% | 0.574 |
| MMseqs2, three iterations, every pair aligned | 72.3% | 0.627 |
| ProtSent-V2-35M, pooled | 68.5% | 0.645 |
| ProtSent-V2-150M, pooled | 74.2% | 0.704 |
| ProtSent-V2-150M, Pfam-whitened residue MaxSim, full gallery | 79.7% | 0.773 |
| ProtSent-ESMC-300M, pooled | 79.5% | 0.768 |
| ProtSent-ESMC-300M, own top 30 reranked by residue MaxSim | **81.5%** | **0.793** |

The gallery contains 2,207 domains. Family scores average over 1,693 queries with a non-self family relative. The all-pairs searches each returned all 4,868,642 directed non-self alignments. The three-iteration searches built profiles from the same gallery. The reranker used the raw 300M checkpoint, with padding and boundary tokens excluded from MaxSim. Four sequences exceeded the archived limit of 1,022 residues. One A100 ran inference. A latency comparison would also need to account for encoding, storing and retrieving candidate residue vectors.

## Where the models differ

- With a strong single-pass MMseqs2 hit (E-value at most 10⁻⁵), reranking lifted 300M family R@1 from 81.5% to 83.5%. MMseqs2 reached 85.2% on these 1,042 queries. The paired model-minus-MMseqs2 interval was −3.4 to 0.0 points. On the remaining 651 queries, the model reached 78.3% and MMseqs2 reached 34.3%. The E-value defines the evaluation subgroup. ProtSent ranks every query by the same rule.
- Among the 240 queries below 90% identity to every audited Pfam, AFDB and STRING source pool before filtering, pooled 300M reached 77.5% family R@1 and the published single-pass MMseqs2 search reached 65.0%. Only eight queries fell below 40% by this criterion. The original training sets underwent further filtering. [Source-pool audit](../../iclr_rebuttal/identity/pool_counts.json)
- With same-family targets removed before ranking, pooled 300M reached 79.3% superfamily R@1. The three-iteration all-pairs MMseqs2 search reached 48.9%. Pfam-whitened frozen ESM-2-650M reached 83.7% on the same task. [ICLR remote retrieval results](../../iclr_rebuttal/analysis/analysis.json)

## Next training comparison

**Local matches.** To retain one-vector search, train the pooled 300M encoder to predict the score gap its residue scorer assigns to two candidates. Generate candidate lists and teacher scores on training families, normalize the summed MaxSim score by query length, and use Sentence Transformers’ existing margin regression loss with cosine similarity. Compare this continuation with the current loss from the same checkpoint and at the same token budget. Choose settings on training-side validation. On an independent family-disjoint evaluation, report paired family R@1 and MAP against both the original encoder and all-pairs MMseqs2, including the strong-alignment subgroup. [MarginMSELoss](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html#marginmseloss)

**Remote matches.** Test the positive-pair sampler separately. The AFDB export sorts by AFDB50 sequence cluster. The sampler closes its buffer whenever the Foldseek structural group changes. Across 135.4 million upstream rows, only 0.029% of expected positives at the 300M run's sampling budget cross AFDB50 clusters, although 79% of pair slots have a partner in another AFDB50 cluster within the same Foldseek group. The launcher records fragmentation in the filtered run. Its input parquet was unavailable on the two checked servers, so the fractions above refer to the upstream file. Hold anchors, group frequency, length distribution and pair count fixed. Change the partner's sequence cluster where possible. Score superfamily retrieval after removing same-family targets. [Export](../../../data_prep.py#L1032) · [Sampler](../../../protein_pipeline.py#L2132) · [Training run](../../../train_esmc_300m_v2.sh#L13)

## Reproduce the comparison

Run `python results/benchmarks/standalone_mmseqs/rerank_300m.py` from the full worktree on a GPU with the checkpoint available. It prints the per-query scores and checks that the pooled vectors match the archived 300M vectors.

The [ICLR archive](../../iclr_rebuttal/README.md) identifies the full worktree containing the ordered FASTA, embeddings and model weights. From its root, run the following to reproduce the single-pass all-pairs search. Use `--num-iterations 3` for iterative profiles. For the three-iteration prefiltered run, omit `--prefilter-mode` and use `-s 7.5 -e 10`. The original single-pass run also used `--max-seqs 300`. The MMseqs2 revision and exact all-pairs options are in [comparison.json](comparison.json). [MMseqs2 user guide](https://www.mmseqs.com/latest/userguide.pdf#page=23)

```bash
fasta=results/iclr_rebuttal/mmseqs_scope/scope.fasta
work=$(mktemp -d)
mmseqs easy-search "$fasta" "$fasta" "$work/hits.tsv" "$work/search" \
  --prefilter-mode 2 -e 1e9 --max-seqs 2207 --threads 8 \
  --num-iterations 1 --format-output query,target,evalue,bits
```

Rank distinct non-self targets by ascending E-value, descending bitscore and ascending target index. Only returned alignments get credit. The additional other-family comparisons discard same-family targets before scoring. The [three-iteration prefiltered hits](three_iteration_hits.tsv.gz), [prefiltered scores](three_iteration_per_query.npz) and [all-pairs scores](full_gallery_per_query.npz) use the archived query order.

From the repository root, the following checks the primary contrast using the saved outputs. Each `delta_95ci` entry contains the mean paired difference and the lower and upper bounds from 10,000 query-bootstrap replicates.

```python
import json
from pathlib import Path
import numpy as np
from bootstrap_ci import boot_ci

folder = Path("results/benchmarks/standalone_mmseqs")
model = np.asarray(json.loads((folder / "rerank_300m.json").read_text())["per_query"]["hit1"])
with np.load(folder / "full_gallery_per_query.npz") as mm:
    eligible = mm["iter1|family|eligible"]
    print(boot_ci((model - mm["iter1|family|hit1"])[eligible]))
```
