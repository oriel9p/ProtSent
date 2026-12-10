# ProtBench transfer with ProtSent-ESMC-300M

With the same trained 300M checkpoint, reranking raised fold-classification accuracy from 69.8% to 74.2% on ProtBench’s remote-homology task. The 3,244 test proteins pool TAPE’s family, superfamily and fold holdouts. The 4.4-point gain is for this combined split. Solubility AUC fell from 0.532 to 0.495 and temperature-stability accuracy fell from 85.7% to 82.7%. [Split definitions and published probes](https://arxiv.org/html/2605.06830v2#A1.SS3)

Raw pooled cosine selects 30 training examples per query. The reranker uses 960-dimensional Pfam-whitened residue vectors and MaxSim to reorder those candidates. Both methods predict from three neighbors by uniform vote or regression mean. Reranking raised the point estimate on 12 of 16 tasks. Across these post-submission comparisons, the query-bootstrap 95% interval was above zero on six tasks, below zero on two and included zero on eight. These per-task intervals have no adjustment for multiple comparisons.

The CSV distinguishes the paper’s pooled Euclidean kNN scores, their current replay, and the paired cosine control. It also lists archived single-pass MMseqs2 scores where the split, metric and gallery sizes agree. MMseqs2 scores classes by their best alignment bit score and predicts regression values from the top hit. Pooled cosine and reranked ProtSent each had a higher point estimate than MMseqs2 on 13 of those 14 tasks. MMseqs2 scored higher on Biomap stability. As in the paper, fold classification and temperature stability use accuracy. All intervals below compare the two ProtSent methods. [Full results](summary.csv) · [Archived alignment results](../../mmseqs_baseline.json)

| Task | Test rows | Metric | Pooled cosine | Whitened MaxSim | Paired difference (95% interval) |
|---|---:|---|---:|---:|---:|
| Binary Subcellular Localization | 1,749 | AUC | 0.900 | 0.906 | +0.006 (-0.003, +0.017) |
| Cloning Classification | 4,791 | Spearman | 0.378 | 0.383 | +0.005 (-0.011, +0.022) |
| Enzyme Catalytic Efficiency | 1,684 | Spearman | 0.687 | 0.691 | +0.003 (-0.010, +0.017) |
| Fluorescence (TAPE) | 27,217 | Spearman | 0.452 | 0.478 | +0.026 (+0.020, +0.033) |
| Material Production | 4,791 | AUC | 0.762 | 0.772 | +0.0098 (+0.0003, +0.0190) |
| Metal Ion Binding | 1,332 | AUC | 0.838 | 0.840 | +0.002 (-0.012, +0.016) |
| Optimal pH | 1,971 | Spearman | 0.606 | 0.618 | +0.012 (-0.008, +0.032) |
| Neuropeptide Precursor Prediction (ProFET/NeuroPID) | 337 | AUC | 0.967 | 0.977 | +0.011 (+0.001, +0.024) |
| Remote Homology (Fold) | 3,244 | Accuracy | 0.698 | 0.742 | +0.044 (+0.035, +0.053) |
| Signal Peptide Prediction (SignalP/ProteinBERT) | 4,152 | AUC | 0.982 | 0.985 | +0.003 (+0.001, +0.006) |
| Solubility (DeepSol) | 2,001 | AUC | 0.532 | 0.495 | -0.037 (-0.053, -0.021) |
| Stability (Biomap) | 12,851 | Spearman | 0.544 | 0.538 | -0.006 (-0.017, +0.005) |
| Subcellular Localisation | 1,842 | AUC | 0.834 | 0.832 | -0.002 (-0.013, +0.009) |
| Temperature Stability | 73,205 | Accuracy | 0.857 | 0.827 | -0.030 (-0.032, -0.028) |
| Thermostability (FLIP) | 1,345 | Spearman | 0.467 | 0.484 | +0.017 (-0.018, +0.051) |
| Variant Effect (GB1) | 1,745 | Spearman | 0.820 | 0.832 | +0.012 (+0.002, +0.022) |

## Coverage and overlap

Temperature Stability is a classification test. The separate Thermostability (FLIP) regression row uses the suite’s random 80/20 split of the supplied training data.

The original 23-task panel also includes SCOPe-40, which already has a whitened 300M score. EC and GO-MF use linear multilabel probes. For this 300M checkpoint, the archive has only pooled results for AAV fitness, antibiotic resistance, beta-lactamase and peptide–HLA binding. The separate CATH-EAT superfamily benchmark uses a one-neighbor readout. The same residue scorer placed a correct superfamily first for 117 of 150 eligible queries. [SCOPe and CATH results](../README.md) · [Archived 23-task results](../../ism/protsent_esmc_300m_v2_knn/)

After truncation to 1,022 residues, none of the test sequences in these 16 tasks exactly matched a sequence used to fit whitening. The fit used identity exclusions for SCOPe and CATH. The transfer-panel check covers exact matches only. Six tasks had exact matches between their test inputs and training galleries. Enzyme catalytic efficiency had the most, with 1,143 of 1,684 test inputs present. On the 541 remaining inputs, Spearman was 0.575 for pooled cosine and 0.597 for MaxSim. The original checkpoint’s training corpus also has documented near-duplicate overlap with the fluorescence and Biomap stability tests. These two rows measure the scoring change on an exposed checkpoint. [Exact overlap counts](input_overlap.csv) · [Query masks](test_in_gallery.npz) · [Paper, Appendix B.5](https://arxiv.org/html/2605.06830v2#A2.SS5)

The ICLR revision text includes a [main-text paragraph](../../../../paper/transfer_results.tex) for the late-interaction results and the [full appendix table](../../../../paper/transfer_appendix.tex).

## Reproduce

From the ProtSent root, run the scorer once per task on a GPU. The transform included here was refitted on the original 3,000 Pfam domains with the archived code and ordered input digest. The encoder uses FP32 weights. MaxSim excludes boundary tokens and accumulates the per-residue maxima in FP32. The summary reader checks the predictions against the saved neighbor labels and uses 2,000 paired query bootstrap draws. Each task JSON records the test and training input fingerprints. [Scorer](../protbench_transfer.py) · [Summary reader](../summarize_protbench_transfer.py)

```bash
bench=results/benchmarks/standalone_mmseqs
out=$(mktemp -d)
HF_HOME=/storage/models/hf_home uv run --no-sync python "$bench/protbench_transfer.py" --task remote_homology --transform "$bench/protbench_300m/residue_transform.npz" --out-dir "$out"
uv run --no-sync python "$bench/summarize_protbench_transfer.py" --input-dir "$out"
```
