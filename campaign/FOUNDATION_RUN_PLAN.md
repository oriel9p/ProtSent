# Training ProtSent for protein and residue features

**Deliverable.** One sequence encoder for whole-protein features, residue features and optional MaxSim retrieval.

**Launch.** The run starts from vanilla ESM-C 300M. Seven B300s trained the early stages. Each development evaluation requests one B300. Train on corrected AFDB structural pairs and unlabeled UniRef50 from the first update cycle. Save a checkpoint after the early comparison, the main training stage and the final anneal.

**Representation.** Keep a 960-dimensional mean over contextual residues as the default global feature. Both candidate models expose the pooled vector and residue features in one encoder pass. The projected candidate adds a separate search vector. A matched early comparison decides which encoder to continue.

**Hard target.** Recover at least half the current ProtSent-to-vanilla deficit on the median of the prespecified global linear-probe tasks where vanilla leads, retain stock residue-probe quality, and reach the current 0.798 SCOPe family MAP with whitened MaxSim. Report absolute scores, paired intervals and missed targets individually. The archived SCOPe score is a final reporting target. Development data alone select the model.

## Which run earns the GPUs?

The existing 300M checkpoint scored higher than vanilla ESM-C on 16 of 23 tasks by kNN and lost 14 under the linear-probe tally. Its SCOPe family MAP reached 0.798 against 0.321 for vanilla when both used whitened MaxSim on their own shortlists. The target is stronger frozen features with competitive retrieval. PLUS provides protein-specific precedent for combining masked prediction and same-family classification. ProtSent’s contrastive objective directly trains independently usable protein vectors. [Run inventory](../RUNS.md#protsent-esmc-300m-v2-vs-its-own-backbone-and-vs-ism-c-23-tasks) · [Matched retrieval](../results/benchmarks/standalone_mmseqs/README.md#matched-300m-backbones) · [PLUS](https://arxiv.org/abs/1912.05625)

| Starting point and training | What the approach bets on | Decision |
|---|---|---|
| Vanilla ESM-C, structural pairs plus masked UniRef50 sequences | Complementary protein-level and residue-level signals support transfer | Main run. It also starts a post-training lineage without the old checkpoint’s DMS exposure. |
| Current ProtSent, continued masked modeling or distillation | Existing retrieval geometry survives further training | Attractive when the goal is to extend that particular checkpoint. It inherits the previous training mixture. |
| AMPLIFY-C, two noisy views of unlabeled proteins | Identity across views supplies enough protein-level supervision | Credible fully self-supervised alternative. Identifying two views of the same protein gives no direct supervision for different homologs. |
| Train MaxSim throughout | Local matching transfers to global features | Strongest case is for search or index compression. The existing 128-dimensional 300M head still trails frozen full-width scoring. |

AMPLIFY-C is FLAIR’s 350M consensus model. Its weights are available here. On the cached SDPA path the ProtSent wrapper passes an additive attention mask to code that casts it to boolean, reversing real tokens and padding. Test mixed-length padding invariance before using scores from this path. E1 supports single-sequence inference as well as optional homolog context, but its official package pins Transformers below 4.57. Native ESM-C offers a pretrained masked-LM head, an established comparator and a current Transformers implementation. [AMPLIFY-C model](https://huggingface.co/flair-bio/amplify-c) · [ProtSent mask](../model_utils.py#L434) · [E1 dependencies](https://github.com/Profluent-AI/E1/blob/main/pyproject.toml) · [Pinned ESM-C](https://huggingface.co/biohub/ESMC-300M/tree/9f21f03f410cff40d1e189d622364f1c2df59eef)

## Training data and objective

**Contrastive batches.** Regroup the shared 135.4M-row AFDB parquet by Foldseek structural group. Draw distinct sequences from that group, preferring different AFDB50 sequence clusters where available. Cap pairs per group. Keep at most one pair per structural group in the effective negative pool and exclude repeated sequences there. Save the realized cross-cluster fraction, fallbacks, groups and pairs seen. The December fix restores complete groups. Its sampler still draws randomly within each group. The available upstream file fragments groups despite its dataset card. [Regrouping](../data_prep.py#L1032) · [Sampler](../protein_pipeline.py#L2010) · [Prior audit](../results/benchmarks/standalone_mmseqs/README.md#next-training-comparison)

**Self-supervised batches.** The raw UniRef50 snapshot is already on shared storage with IDs, sequences and 68.35M training rows. Tokenize it with the selected ESM-C tokenizer. Apply the base model’s masked-residue convention, scoring only selected real residues. This includes proteins outside the high-confidence structural corpus. Use AFDB as the sole relation source this time. Pfam serves as an unlabeled whitening calibration set. Retain PPI as an evaluation of what dropping STRING costs. [UniRef50 snapshot](https://huggingface.co/datasets/agemagician/uniref50_09012025/tree/602f7b291ba88cf9f32d2191b066482948f84444)

**Exposure.** Freeze development and final panel IDs first. Hold out whole Foldseek groups for relation validation. Filter both training draws against the protected feature and retrieval panel sequences before pairing or cropping. Remove exact matches and apply the declared 40% identity and 80% benchmark-sequence coverage filter, using domain coverage for domain queries. Save the ordered manifests and counts. Historical dc40 files are missing at the configured path. Build a fresh filtered draw from the raw sources. This establishes post-training exposure for the named panels. Vanilla pretraining exposure is shared with the frozen control. [Existing filter](../decontaminate_pretrain.py) · [Earlier controls](../results/iclr_rebuttal/README.md)

**One encoder and two losses.** On AFDB batches train a symmetric cosine MNRL in Sentence Transformers, averaging the forward and reverse cross-entropies. Use the same structural group and exact-sequence exclusions across all training ranks. On UniRef50 batches update the same encoder through its pretrained masked-residue head. Start with equal budgets of non-padding input residues per stream, counting both members of a pair. Fix the target tokens per source across the early comparison. Start with AdamW, a proposed peak LR of 3e−5, short warmup and one final decay. Keep the masked-residue targets on the selected real tokens. [ST ranking losses](https://sbert.net/docs/package_reference/sentence_transformer/losses.html) · [ST masked-LM example](https://www.sbert.net/examples/sentence_transformer/unsupervised_learning/MLM/README.html)

**Spend one comparison on representation quality.** Arm A applies MNRL directly to the pooled vector. Arm B adds a residual two-layer projection at width 960 with GELU, initializing only its final affine map to zero so the search vector starts equal to the pooled vector. In B the contrastive gradient still reaches the backbone. MLM, pairs, minibatch order, initialization of the backbone and token exposure stay matched. Export a named feature readout before the projection and a named search readout after it. Check both from the same cached encoder pass. The existing 150M sweep found a 4.6-point advantage for an intermediate layer over the final layer on a sampled fold-classification probe. It motivates testing which features survive post-training. It does not establish that a head will solve the 300M trade-off. [Layer sweep](../results/benchmarks/layer_probe_sweep_150m.json) · [SimCLR](https://proceedings.mlr.press/v119/chen20j.html) · [ProtST](https://proceedings.mlr.press/v202/xu23t.html)

SimCSE supplies a positive through two noisy views. AFDB already supplies cross-protein positives. TSDAE trains a decoder to reconstruct a sequence through a pooled bottleneck. Native masked modeling directly exercises residue features with a pretrained head. Use MaxSim at evaluation. Refit the residue whitening transform for each checkpoint on the same fixed training-side domains. Compare raw and whitened residues on the same raw-pooled shortlist. [SimCSE](https://aclanthology.org/2021.emnlp-main.552/) · [TSDAE](https://aclanthology.org/2021.findings-emnlp.59/) · [ProtSent whitening results](../results/benchmarks/standalone_mmseqs/README.md#where-whitening-helps)

## Training and checkpoint selection

Each cycle takes one AdamW step on symmetric Sentence Transformers MNRL and one on masked residues. Both steps update the entire ESM-C backbone. The masked objective uses the native ESM-C head and continues until its cumulative count of input residues catches up with the AFDB stream. The batch has 672 structural pairs across seven GPUs. Every protein sees 671 in-batch negatives in each direction. BF16 autocast keeps master weights and the cosine reduction in FP32. The learning rate warms to 3e−5 over 15 million residues per source. [Trainer](train_foundation.py) · [Environment](foundation_b300_requirements.txt)

| Seven-B300 layout at 512 tokens | Pairs per rank | Encoder minibatch | Median warm cycle | Peak reserved per rank |
|---|---:|---:|---:|---:|
| Ordinary MNRL | 96 | 96 | 1.95 s | 158.2 GiB |
| Cached MNRL | 96 | 48 | 2.48 s | 93.0 GiB |
| Ordinary MNRL | 144 | 144 | 2.88 s | 234.6 GiB |

Each median covers four cycles after startup on the same timing sample. A cycle includes both optimizer steps. The 1,008-pair layout had little memory headroom. The two 672-pair arms therefore train sequentially on seven ranks with ordinary MNRL. At 1,024 tokens, cached MNRL with minibatches of 48 completed four cycles on the screened data and dispatched cuDNN scaled dot-product attention. On the first 12,096 accepted pairs, 7.6% had a member clipped at 512 tokens and 0.8% at 1,024.

1. Train the direct and projected arms for 144 cycles on identical AFDB pairs and masked UniRef50 examples. This is 96,768 positive pairs per arm. The first four cycles of the direct arm are saved and resumed. Both arms use the same immutable starting shards. Evaluate solubility AUC, DisProt MCC and held-out AFDB MAP.
2. Continue the projected arm if it improves at least one development metric by 0.005 with a paired interval above zero. Each other metric must stay within 0.010 on its point estimate and avoid a paired loss of 0.005 or more. Otherwise continue the direct arm. Save all scores and the reason in `decision.json`. [Development comparison](foundation_compare.py)
3. Resume the selected optimizer and training cursor through 1,600 cycles using the first draw of structural pairs. Save at 672 cycles so training can use the first screened shards while the rest are being prepared. Expand the draw with fresh members from the same training groups. Each group supplies up to four pairs per draw and 32 across draws. The trainer keeps one group and each distinct sequence only once in a global contrastive batch.
4. Size the remaining training from the screened pairs and available masked residues. The budget calculation leaves 2% for incomplete batches and collisions after truncation. Train the first 80% of the resulting cycles at 512 tokens. Train the last 20% at 1,024 with cached MNRL and a cosine decay toward 0.1 times peak LR. The exposure calculation is saved in `exposure_budget.json`. Training and final evaluation have a common 66-hour deadline. [Stages](foundation_stage.py)
5. Score the 144-cycle winner, first-draw checkpoint, bulk checkpoint and annealed checkpoint on the same development proteins. Retain checkpoints for which none of the others equals or exceeds every metric with a strict gain in one. Rank those checkpoints by mean progress on the three metrics, using the observed vanilla-to-archived gap on each to set the units. Select the earliest within 0.05 of the best mean progress. The locked choice and the individual paired comparisons go in `selected.json`. [Reference scores](../results/benchmarks/foundation_300m/README.md)

The bulk and annealing stages include a further draw from previously unscreened AFDB members. Each Foldseek group can contribute up to 32 additional pairs. Both proteins must come from different AFDB50 sequence clusters and pass the same benchmark screen. When several pairings are possible, the sampler favors cluster pairs that the earlier draws represented least, while preserving the attainable number of cross-cluster pairs. New pair shards are shuffled together on resume. The saved manifest preserves the order of previously supplied rows. [Sampler and audit](prepare_foundation_data.py)

Bulk training can start on screened shards while preprocessing continues. Run the optional `bulk-bridge` stage after the first draw. In Slurm, give `bulk` an `afterany` dependency on the bridge and retain its dependencies on both data preparation arrays. Bulk resumes the latest saved checkpoint and fixes the final exposure budget once preparation finishes. On two B300s the trainer uses cached contrastive minibatches of 48 and limits each masked minibatch to 32,768 padded positions per GPU. The effective contrastive batch still has 672 pairs and each cycle still matches useful residues between objectives. GPU count can change the assignment of random masks on resume.

For the extended draw, bulk waits for the data audit to finish. On this cluster, `campaign.foundation_scale` can adjust the pending bulk and annealing requests to the largest available allocation of 2, 4, 6 or 7 B300s. A running stage keeps its allocation.

To move a running stage to more GPUs, queue its replacement with an `afterany` dependency on the running job and point pending downstream jobs at the replacement before requesting a stop. Creating `.stop` in the active stage directory lets the trainer finish its current contrastive and masked updates and save the optimizer, data cursors and buffered examples together. Check the saved checkpoint in `status.json`. A resubmitted bulk or annealing job continues from the latest complete checkpoint. Annealing retains the learning-rate schedule set at the end of bulk training.

## Evaluation and artifacts

The first final evaluation scores solubility on whole-protein features, secondary structure on frozen residue features, and SCOPe family retrieval using pooled cosine, raw MaxSim and whitened MaxSim. Whitening is fitted anew for each encoder on training-side Pfam domains. Both MaxSim variants use the same raw-pooled shortlist of 30 candidates per encoder. The comparison includes saved MMseqs2 rankings. A second GPU scores frozen protein features on the complete localization and temperature test splits using the same probes for all three encoders. The remaining ProtBench, CATH and DGEB panels are follow-up evaluations. The data preparer protects their named sequences up front. [Final evaluator](foundation_final.py) · [Global feature probes](foundation_transfer.py) · [Original 300M retrieval results](../results/benchmarks/standalone_mmseqs/README.md)

For checkpoints with a learned search projection, the final evaluator also builds a 30-candidate shortlist from that vector. It reports candidate coverage for each list and paired retrieval scores against the same encoder's residue-mean shortlist. Both lists use the same residue embeddings and whitening fit.

On localization and temperature, the locked checkpoint also gets a paired comparison of raw and whitened protein features. For each task, fit full-rank whitening on its training protein vectors without the labels, refit the same linear probe, and compare its predictions on the same test proteins. Both probes use vectors from one encoder pass per protein.

The cluster run lives under `/storage/users/ddofer/protsent_foundation`. The `data` directory holds filtered Parquet shards, the protected sequences, and the input manifests. Each stage writes named checkpoints and a `status.json` with its step, token counts, stop reason and checkpoint path. The `dev_eval` directory holds feature predictions and digests for the compared panels. The final report is produced only for the checkpoint named by `selected.json`. Use `HF_HOME=/storage/models/hf_home` on this cluster and the pinned environment linked above.

To load an exported checkpoint from a checkout of this repository:

```python
from campaign.train_foundation import ProteinFoundation

model = ProteinFoundation.from_checkpoint(checkpoint, device="cuda").eval()
batch = model.tokenize(sequences, max_tokens=512)
import torch
with torch.inference_mode():
    features = model.readouts({k: v.to(model.device) for k, v in batch.items()})
```

`feature_embedding` is the 960-dimensional residue mean. `search_embedding` applies the learned projection when present. `residue_embeddings` and `residue_mask` provide individual amino-acid features. Standard Sentence Transformers encoding returns the residue mean. The native pretrained head is retained for masked modeling. The optimizer, consumed input files, buffered rows and cursors live in `trainer_state.pt`.
