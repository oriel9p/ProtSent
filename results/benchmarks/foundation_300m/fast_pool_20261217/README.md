# What does ProtSent add beyond whitening?

**ProtSent retrieves structural relatives better than vanilla ESM-C.** With whitening applied to both models, the paper’s 300M ProtSent reached .766 mean average precision (MAP) on SCOPe-40 family retrieval versus .579 for ESM-C. The gain was smaller on ESM-2.

Frozen feature tests give a different answer. Vanilla ESM-C still led on solubility and temperature prediction in the later 300M experiments.

## How much of the gain does whitening explain?

We reanalyzed the [November scores](../../../iclr_rebuttal/analysis/analysis.json) for 1,693 queries with a family relative in the gallery. Each encoder had its own whitening transform fitted to the same 49,055 filtered Pfam domains. All rows use cosine similarity between pooled vectors. The paired intervals resample whole superfamilies.

| SCOPe-40 family MAP | Vanilla | Whitened vanilla | ProtSent | Whitened ProtSent | Gain when both are whitened, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| ESM-2 35M | .422 | .590 | .645 | .661 | +.071 [.039, .111] |
| ESM-2 150M | .424 | .693 | .704 | .727 | +.034 [.013, .056] |
| ESM-C 300M | .221 | .579 | .768 | .766 | +.186 [.153, .216] |

At 150M, unwhitened ProtSent and whitened ESM-2 differ by .011 MAP [−.011, .033]. **Whitening both gives ProtSent a clear MAP advantage.** The Recall@1 difference remains inconclusive with this bootstrap. On CATH superfamily classification, neither ESM-2 size shows a clear advantage over whitened vanilla. The [CATH results](../../../iclr_rebuttal/analysis/analysis.json) favor ProtSent on ESM-C.

**ProtSent also outperformed ISM-C on the same candidates.** In a [later evaluation of three models based on ESM-C 300M](../../standalone_mmseqs/README.md#matched-300m-backbones), ProtSent led ISM-C by .084 family MAP [.073, .094] even when both reranked the same 30 candidates from ProtSent. This comparison tests residue scoring on fixed candidates. The models trained under different conditions.

## December experiments on remote superfamily retrieval

The [December run](../README.md) started from vanilla ESM-C 300M and alternated contrastive learning on AFDB structural pairs with masked language modeling on UniRef50. Both the data and objective changed from the paper’s V2 recipe. To isolate the value of combining supervision sources, we still need single-source runs with the final V2 recipe.

We compared checkpoints at cycles 1,600 (early) and 18,967 (late). For SCOPe-40 superfamily retrieval, we removed same-family candidates and ranked the remaining proteins for 1,660 queries with a relative in another family of the same superfamily. Each model chose its own top 30. MaxSim then scored each query residue against its closest match in each candidate, using residues whitened on 3,000 Pfam domains.

| SCOPe-40 outside-family MAP | Cosine | After MaxSim |
|---|---:|---:|
| Vanilla ESM-C | .121 | .169 |
| Vanilla with whitened protein means | .370 | .374 |
| Vanilla with a linear map to the early model’s search vectors | .556 | .545 |
| Paper checkpoint, residue mean | .588 | .617 |
| Cycle 1,600, residue mean | .710 | .736 |
| Cycle 1,600, learned search projection | .734 | .750 |
| Cycle 18,967, learned search projection | .739 | .754 |

When both checkpoints chose candidates by mean residue embeddings and reranked with MaxSim, cycle 1,600 gained .119 MAP [.082, .154] over the paper checkpoint. With its learned search projection and MaxSim, the early checkpoint led whitened vanilla by .377 [.287, .456]. The early and late projections differed by −.003 [−.035, .024] after reranking.

## Earlier layers recover some of the lost property signal

We fitted linear probes on 4,096 training proteins per task and selected regularization in three training folds. The table reports validation ROC AUC. The [earlier scores](../README.md) used fixed regularization on the same solubility split. Tuning regularization raised vanilla AUC from .706 to .743. The three-layer probe concatenates residue means from layers 10, 20 and 30 in one encoder pass.

| Frozen encoder | Readout | Solubility | Binary localization | Temperature classification |
|---|---|---:|---:|---:|
| Vanilla ESM-C | Final mean | .743 | .954 | .985 |
| Vanilla ESM-C | Three means | .764 | .965 | .984 |
| Cycle 1,600 | Final mean | .707 | .952 | .924 |
| Cycle 1,600 | Three means | .747 | .963 | .961 |
| Cycle 18,967 | Final mean | .672 | .933 | .785 |
| Cycle 18,967 | Three means | .748 | .966 | .955 |

With the same three layers, both trained encoders still trail vanilla on solubility and temperature. The localization differences are inconclusive.

**Local pooling helped a task-specific predictor on vanilla.** Averaging predictions from the three-layer probe and a supervised [bag-of-mer head](https://doi.org/10.1093/bioinformatics/btaf178) raised solubility AUC from .764 to .781, a gain of .016 [.010, .023]. The head attends to overlapping windows of 20 residues. Freezing this head after solubility training gave .808 localization AUC with a new linear probe, versus .954 for the final mean. Training bag-of-mer attention directly on all three layers gave no clear solubility gain over the three means.

<details>
<summary>Replay the retrieval comparisons and inspect the full results</summary>

Run from the repository root with NumPy. No models or GPU are needed.

```bash
python -m results.benchmarks.foundation_300m.fast_pool_20261217.replay
```

The [replay](replay.py) compares models on the same queries within each experiment, using [November predictions](../../../iclr_rebuttal/analysis/per_query.npz) and [December per-query scores](scope_ap.npz). It resamples whole superfamilies 5,000 times, keeping equal weight per query. The archived November intervals resample individual queries. CATH and the fixed-candidate ISM-C comparison use their linked analyses. These exploratory comparisons reuse SCOPe and have no adjustment for multiple comparisons.

- [Retrieval scores](scope.csv) include each shortlist before and after reranking. The December mean-pooling runs average residue tokens only. The December whitening and regression baselines fit on the same 4,090 solubility training proteins after excluding six exact SCOPe overlaps. The linear map uses the teacher’s search vectors without property labels. [Other development metrics](retrieval.csv) include AFDB retrieval and disorder.
- [Property predictions summarized by method](comparisons.csv) and [joint three-layer heads](joint.csv) give paired DeLong intervals for fixed predictions. Validation sizes were 6,934, 1,714 and 62,966 in table order. Heads used one seed. The transfer experiment removed 11 solubility training proteins shared with the other panels.
- In the tables, `first` and `late` denote cycles 1,600 and 18,967. `midpoint` averages vanilla and late weights. `concat` joins three means, `head` uses target labels, `combo` averages probabilities and `transfer` freezes a solubility head. Deltas subtract the named reference.

The public [V2 weights](https://huggingface.co/GrimSqueaker/ProtSent-V2-ESMC-300M) are the paper checkpoint. The December checkpoints and projections are separate experiments.

</details>
