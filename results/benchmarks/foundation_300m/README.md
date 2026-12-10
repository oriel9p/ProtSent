# ProtSent-300M development benchmarks

Archived ProtSent retrieves structural relatives better than the vanilla ESM-C 300M encoder. Vanilla gives better frozen features for solubility and residue disorder. These results set the reference points for continued pretraining.

| Development measure | Vanilla ESM-C | Archived ProtSent | ProtSent minus vanilla (paired 95% CI) |
|---|---:|---:|---:|
| Solubility, protein AUC | 0.706 | 0.672 | −0.034 [−0.049, −0.020] |
| DisProt disorder, residue MCC | 0.422 | 0.356 | −0.066 [−0.110, −0.022] |
| AFDB structural groups, MAP | 0.560 | 0.937 | +0.377 [+0.350, +0.404] |

Both encoders use the same 510-residue input cap and the same mean of residue features. The solubility probe trained on 4,096 proteins and scored 6,934 validation proteins. The disorder probe trained on 512 proteins and scored 120,701 residues from 337 validation proteins. Both use standardized logistic regression. Validation sequences that also appear in the train or test split after truncation are excluded. [Scores and input digests](reference_metrics.json)

AFDB retrieval uses 2,108 proteins from 512 Foldseek groups. Each query ranks the rest by pooled cosine similarity. Recall@1 was 0.741 for vanilla and 0.971 for archived ProtSent. The new run holds out these groups. The archived model trained on AFDB and may have seen them. The AUC interval uses paired DeLong variance. The other intervals resample proteins for disorder and structural groups for retrieval.

## December 10 training launch

The new run starts from vanilla ESM-C 300M. It trains the same encoder on AFDB structural pairs with Sentence Transformers and on masked UniRef50 residues. Development results choose between applying the contrastive loss directly to the protein vector and training it through a small projection. [Recipe and measured batch performance](../../../campaign/FOUNDATION_RUN_PLAN.md)

**The projected checkpoint earned the continuation.** After the same 96,768 structural pairs and matched masked-residue exposure, the projection improved residue-disorder MCC over direct training. The two arms had similar solubility and structural retrieval scores. Against archived ProtSent, this early checkpoint gave stronger frozen features on both solubility and disorder. Archived ProtSent still led on structural retrieval. [Per-task paired intervals, input digests and training exposure](pilot_selection.json)

| Development measure | Direct, cycle 144 | Projected, cycle 144 | Projected minus archived ProtSent (paired 95% CI) |
|---|---:|---:|---:|
| Solubility, protein AUC | 0.684 | 0.687 | +0.015 [+0.001, +0.030] |
| DisProt disorder, residue MCC | 0.407 | 0.420 | +0.064 [+0.023, +0.105] |
| AFDB structural groups, MAP | 0.879 | 0.882 | −0.054 [−0.067, −0.042] |

After 1,600 cycles the model matched archived ProtSent on structural retrieval and vanilla ESM-C on residue disorder. Solubility fell from 0.687 at cycle 144 to 0.672. The earlier checkpoint remains eligible for final selection. [Scores and paired intervals](first_draw.json)

| Development measure | Vanilla ESM-C | Archived ProtSent | New ProtSent, cycle 1,600 |
|---|---:|---:|---:|
| Solubility AUC, pooled protein features | 0.706 | 0.672 | 0.672 |
| DisProt MCC, residue features | 0.422 | 0.356 | 0.422 |
| Held-out AFDB MAP, global search vector | 0.560 | 0.937 | 0.940 |

The selected encoder had seen 1,075,200 AFDB pairs and 1,888,047 UniRef50 sequences at this checkpoint, with 431 million input residues from each source. Of the positive pairs, 62.3% joined different AFDB50 sequence clusters within the same Foldseek structural group. MaxSim and whitening enter the final retrieval evaluation.

The final SCOPe evaluation also tests the learned search projection as a shortlist generator. For each shortlist, the raw and whitened MaxSim readouts rerank the same 30 candidates. The report compares the projected and residue-mean shortlists on the same queries. Encoders without a projection use their residue mean. This secondary comparison enters the report after checkpoint selection. [Final evaluator](../../../campaign/foundation_final.py)

### Whitening before and after training

Whitening the frozen ESM-C protein vector raised AFDB development MAP from 0.560 to 0.819. Centering alone scored 0.560. For the cycle-1,600 checkpoint, whitening the learned search vector reduced MAP from 0.940 to 0.929. Each fit used 4,096 solubility training proteins without their labels. All checkpoints ranked the same 2,108 proteins from 512 held-out structural groups. These are pooled readouts of existing checkpoints. Training a search head from a whitened initialization is a separate experiment. [Paired results](whitening_dev.json) · [Reproduction script](whitening_dev.py)

At cycle 1,600 the two global vectors serve different uses. The learned search projection raised held-out AFDB MAP from 0.935 for the residue mean to 0.940. The two vectors gave nearly identical solubility AUC. Whitening reduced solubility AUC by about 0.004 for either vector when the linear probe was refitted on the same proteins. Frozen vanilla ESM-C showed a similar loss, from 0.706 to 0.702. The default feature extractor returns the raw residue mean. [Matched readouts and paired intervals](whitening_dev.json)

The exported Sentence Transformers `Dense` layer takes the original vanilla protein mean as `sentence_embedding` and adds `search_embedding`. It can serve search immediately or initialize a trainable head. Load it from the shared experiment with `Dense.load("/storage/users/ddofer/protsent_foundation/whitening/vanilla-search-head")`. To regenerate the layer from the development caches, pass `--export-vanilla DIRECTORY` to the reproduction script.

### Additional cross-cluster pairs

In the first 16 of 32 AFDB buckets, 24,122 of 394,162 represented Foldseek groups supplied the maximum 32 pairs. Those groups supplied 46% of the pairs that crossed AFDB50 clusters. The additional draw uses fresh members and adds up to 32 cross-cluster pairs per group, favoring new combinations of sequence clusters. Job 62771 prepares the draw. The audit records the actual number of additional pairs and distinct new cluster combinations under `afdb.cross_extension`. [Data preparation](../../../campaign/prepare_foundation_data.py)

| Stage | Slurm job | Saved result under `/storage/users/ddofer/protsent_foundation` |
|---|---|---|
| Direct and projected training, 144 cycles | 62656 and 62672 direct, 62673 projected | `direct/`, `projected/` |
| Compare the two arms on development proteins | 62675, 62676, then 62682 | `dev_eval/` and `decision.json` |
| Continue the selected arm | 62705 through cycle 672, 62684 through cycle 1,600, 62761 on available screened shards, 62685 on the full draw, 62686 anneal | `first-draw/`, `bulk-bridge/`, `bulk/`, `annealed/` |
| Score stages and select the final checkpoint | 62687–62690 | `dev_eval/` and `selected.json` |
| Score the locked checkpoint on SCOPe, solubility and SS3 | 62693 | `final_eval/results.json`, whitening transform and predictions |
| Score frozen protein features on localization and temperature, including raw versus whitened features of the selected checkpoint | 62710 | `transfer_eval/results.json`, per-protein predictions and fitted whitening transforms |

Each stage saves the native ESM-C masked model, tokenizer, pooling configuration and training cursor. An optional `projection.safetensors` supplies the search readout. Copy the checkpoint directory to use it on another machine with this repository and the pinned runtime. Training resume also needs the immutable Parquet shards at their recorded paths. Weights and source corpora live on shared storage. Git holds the training and evaluation code, reference scores and run index.

The continuation resumed on two available B300s. Job 62759 tested both context lengths on this layout. PyTorch dispatched fused cuDNN attention at 512 and 1,024 tokens. Job 62784 adjusts pending stages to use up to seven B300s as capacity returns. Every layout uses 672 pairs per contrastive update. [Continuation settings](../../../campaign/FOUNDATION_RUN_PLAN.md#training-and-checkpoint-selection)

For the complete comparison from another machine, copy `decision.json`, `selected.json` and both `final_eval/` and `transfer_eval/` from the shared run after the corresponding jobs finish. The training and evaluation paths use ProtBench revision `ea5d21ddbca972cf4d0a185be523c9f708a9b84f`. [ProtBench revision](https://github.com/ddofer/ProtBench/tree/ea5d21ddbca972cf4d0a185be523c9f708a9b84f)

To rebuild the two training streams, use `campaign/prepare_foundation_data.py` in the pinned environment. Run `partition`, `panels` and `dev`, then run `pairs`, `expand` and `extend` for each AFDB bucket 0–31 in that order. Run `mlm` for UniRef buckets 0–31 and `mlm-smoke` for the additional disjoint shard. Each command accepts `--run` and `--threads`. The final `audit` command verifies overlap, group membership, measured exposure and shard hashes. On the cluster it runs as job 62683. Set `HF_HOME` to a cache containing the pinned snapshots, `PROTSENT_DATA_DIR` to the raw AFDB and Pfam directory, and `PROTBENCH_DIR` to the prepared ProtBench checkout. Set `PROTSENT_ARCHIVED_300M` to the previous checkpoint when reproducing the final comparison on a different machine.

## Reproduce a checkpoint evaluation

From the ProtSent checkout, run the following on the cluster. Set `MODEL` to the checkpoint directory and `NAME` to a unique name.

```bash
work=/storage/users/ddofer/protsent_foundation
sbatch --output="$work/logs/dev-%j.out" campaign/foundation_dev.sbatch \
  --model "$MODEL" --name "$NAME" --output-dir "$work/dev_eval" \
  --afdb "$work/data/dev/pairs-dev.parquet"
```

Use the pinned vanilla checkpoint `biohub/ESMC-300M@9f21f03f410cff40d1e189d622364f1c2df59eef`. For the archived model, pass `--legacy-protsent` with the local `protsent_esmc_300m_v2/final` directory. Each evaluation saves the model and input digests, scores, and validation predictions under `dev_eval/$NAME`. New checkpoints with a search projection report both pooled readouts.

On another machine, install the pinned environment, set `HF_HOME` to its shared Hugging Face cache, and set `PROTBENCH_DIR` to the ProtBench checkout with its prepared DisProt data. Download `proteinea/solubility` at revision `f5d61354d710c003848c74434f604ebf57f7208e` into that cache. Run `campaign/foundation_dev.py` with the same three inputs and an output directory. [Environment](../../../campaign/foundation_b300_requirements.txt) · [Development evaluator](../../../campaign/foundation_dev.py) · [Data preparation](../../../campaign/prepare_foundation_data.py) · [Pilot comparison](../../../campaign/foundation_compare.py)

### Larger continued-pretraining run

This run branches from the completed 512-token bulk checkpoint. It retains the optimizer, the masked-residue objective and the learned search projection. The original annealed checkpoint and its benchmark results provide the comparison. The continuation uses the same protected panels and holds out the same Foldseek groups.

AFDB preparation draws previously unused members within each group, prioritizes pairs across AFDB50 sequence clusters, and shuffles the output into stripes. The screening budget is 500,000 candidates per part across 128 parts. The AFDB audit records the achieved positive-pair count. UniRef50 preparation covers all 51.1 million previously unread source rows, including the unused portion of the earlier smoke bucket. Screening and the development split determine how many reach the training stream.

At startup, the trainer times global batches of 672 and 1,344 pairs from the same checkpoint and input stream. It uses 1,344 when it fits and sustains at least 95% of the smaller batch’s pairs per second. Both layouts include the masked-residue step in timing. The contrastive loss gives extra weight to high-cosine in-batch negatives using Sentence Transformers’ built-in hardness weight of 1 on the query-to-document direction. The sampler excludes other pairs that share a Foldseek group, encoded sequence or known AFDB50 cluster. Final benchmarks assess these changes together.

| Work | Slurm job | Output under `/storage/users/ddofer/protsent_foundation/more/` |
|---|---|---|
| Screen unused UniRef50 and AFDB candidates | 62836 and 62841 | `data/train/` and shard manifests |
| Audit AFDB pairs against the prior draw and protected groups | 62842 | `data/afdb_audit.json` |
| Time the batch sizes and train | 62843 | `batch-choice-*.json`, `plan.json`, checkpoints and `latest.json` |
| Score development tasks and lock the last advanced checkpoint | 62844 | `dev_eval/` and `selected.json` |
| Score SCOPe, MaxSim, MMseqs2 and frozen feature transfer | 62845 and 62846 | `final_eval/` and `transfer_eval/` |

The CPU watcher (62847) adjusts the pending training request to 2, 4, 6 or 7 B300s. Training reserves time for the final benchmarks by stopping before 02:00 Israel time on December 13, 2026. A saved partial checkpoint is eligible for evaluation. Compare the same tests in the original and continuation run directories. [Batch pilot](../../../campaign/foundation_batch_pilot.py) · [Training and resume](../../../campaign/foundation_more_stage.py)

To reproduce on another cluster, use the same pinned data, environment and original bulk checkpoint. Run `campaign.foundation_more_mlm --bucket` for buckets 32–127 and `campaign.foundation_more_data draw --task` for tasks 0–127. Both Python modules take `--run ROOT --threads N`. Run `campaign.foundation_more_data audit --run ROOT` when all parts finish. The CPU batch wrapper accepts a shared code checkout through `FOUNDATION_PREP_CODE` and its Python through `FOUNDATION_PREP_PYTHON`. Submit `campaign/foundation_stage.sbatch more ROOT` for training and add `--eval` for development. The final and transfer batch scripts take `ROOT/more`. Set `PROTSENT_TRAIN_UNTIL` to an ISO 8601 timestamp with a UTC offset for a future run.
