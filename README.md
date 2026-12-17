# ProtSent: Protein Sentence Transformers

[![arXiv](https://img.shields.io/badge/arXiv-2605.06830-b31b1b.svg)](https://arxiv.org/abs/2605.06830)

The [ICLR 2027 submission and author responses](https://openreview.net/forum?id=1c3pKiIRXP) describe the three-backbone study. The [rebuttal results](results/iclr_rebuttal/README.md) include the held-out whitening comparison and alignment scores. The root [ProtSent.pdf](ProtSent.pdf) and [NeurIPS rebuttal](rebuttal/FINAL_rebuttal.md) are earlier versions.

In post-submission experiments, the same ProtSent-ESMC-300M checkpoint reached **82.2% family R@1 and 0.798 MAP** on SCOPe-40. It retrieves 30 candidates with raw pooled cosine and reranks them with full-width, Pfam-whitened FP16 residue MaxSim. The paper's pooled 300M row reached 79.7% and 0.769. The reranker also reached 78.0% superfamily accuracy on CATH-EAT. [Current benchmark tables](results/RESULTS.md#post-submission-300m-maxsim-benchmarks) · [Paired results and replay](results/benchmarks/standalone_mmseqs/README.md)

ProtSent trains protein language models to place related sequences near one another. The ICLR ESM-2 models use Pfam families, AlphaFold DB structural clusters and STRING interactions. The ESM-C model also uses deep mutational scanning data. [Training runs and checkpoints](RUNS.md)

**Models:** [ProtSent-ESM2-35M](https://huggingface.co/oriel9p/protsent-esm2-35M) | [ProtSent-ESM2-150M](https://huggingface.co/oriel9p/protsent-esm2-150M) | [ProtSent-V2-35M](https://huggingface.co/GrimSqueaker/ProtSent-V2-35M) | [ProtSent-V2-150M](https://huggingface.co/GrimSqueaker/ProtSent-V2-150M) | [ProtSent-V2-ESMC-300M](https://huggingface.co/GrimSqueaker/ProtSent-V2-ESMC-300M)

## Where the results are

[What does ProtSent add beyond whitening?](results/benchmarks/foundation_300m/fast_pool_20261217/README.md) compares all three paper checkpoints with whitened backbones, then reports the separate December ESM-C experiments on retrieval and property prediction.

Start with **[RUNS.md](RUNS.md)** — one section per trained model, what it was trained on,
where its numbers live, and which figures are authoritative when two exist.

| you want | go to |
|---|---|
| Which model is which, and its config | [RUNS.md](RUNS.md), top table |
| ProtSent-V2 vs the ESM-C / ISM-C baselines, summarised | [RUNS.md](RUNS.md) § `ISM-C-300M`, "TLDR" |
| Per-task numbers for every arm, both probes | [results/benchmarks/ISM_COMPARISON.md](results/benchmarks/ISM_COMPARISON.md) |
| SCOPe-40 retrieval with confidence intervals | `results/benchmarks/scope40_bootstrap_ci*.json` |
| Raw per-arm CSVs | `results/benchmarks/{v3,v2_150m,ism}/` — see the READMEs there |
| ICLR submission and replies | [OpenReview](https://openreview.net/forum?id=1c3pKiIRXP) |
| ICLR experiment code and outputs | [Analysis scripts](iclr_rebuttal/) and [results by comparison](results/iclr_rebuttal/README.md) |
| Standalone ProtSent search versus MMseqs2 | [SCOPe and CATH accuracy, pooled versus residue whitening, GPU timing and cache size](results/benchmarks/standalone_mmseqs/README.md) |

Reproduce a comparison without retraining anything:

```bash
uv run --no-sync python ism_comparison.py    # -> results/benchmarks/ISM_COMPARISON.md
uv run --no-sync python build_comparison.py  # -> results/benchmarks/COMPARISON.md
```

## Setup

Requires Python 3.13+, NVIDIA GPU with CUDA, and `uv` (recommended) or `pip`.

```bash
# With uv (recommended)
uv venv .venv && source .venv/bin/activate && uv sync

# Or with pip
python -m venv .venv && source .venv/bin/activate && pip install -e .
```

Verify the install:

```bash
python protein_pipeline.py train --help
python protein_benchmark_suite.py --help
```

## Data preparation

Each training dataset is prepared separately. Run only the ones you need.

```bash
# Core dataset (start here)
python data_prep.py --dataset pfam

# Additional datasets
python data_prep.py --dataset afdb --limit_gb 5
python data_prep.py --dataset stringdb        # requires MMseqs2
python data_prep.py --dataset dms
python data_prep.py --dataset pfam_hard_negatives
```

Quick smoke test with Pfam only:

```bash
python data_prep.py --dataset pfam --fast
```

## Training

Smoke test (single GPU, small data):

```bash
CUDA_VISIBLE_DEVICES=0 python protein_pipeline.py train \
  --files data/pfam_sorted.parquet \
  --model facebook/esm2_t12_35M_UR50D \
  --loss_mode cached_mnrl \
  --batch_size 8 --max_map_rows 256 --dataloader_num_workers 0 \
  --fast --no_resume --run_name smoke_test
```

Multi-dataset contrastive training:

```bash
python protein_pipeline.py train \
  --files data/pfam_sorted.parquet data/afdb_sorted.parquet \
         data/stringdb/stringdb_train.parquet \
  --model facebook/esm2_t12_35M_UR50D \
  --loss_mode cached_mnrl \
  --multi_dataset_sampler proportional --max_map_rows 0 \
  --batch_size 1024 \
  --run_name protsent_35m
```

For ESM-2 150M, replace the model name with `facebook/esm2_t30_150M_UR50D`.

Training expects every Foldseek group in one consecutive run. If an older AFDB parquet is sorted by AFDB50 sequence cluster, regroup it into a new directory before passing it to the loader. This preserves its rows and whatever benchmark filtering the input already had.

```bash
python data_prep.py --dataset regroup_afdb \
  --afdb_source data/afdb_sorted.parquet --data_dir data/regrouped
```

Pass `data/regrouped/afdb_sorted.parquet` to training. The 300M launcher accepts its path as `AFDB_FILE`. Set `DMS_FILE=""` in that launcher to run contrastive training only. For published runs and their historical data recipes, use [RUNS.md](RUNS.md).

Start a fresh run when changing inputs, sampling, or world size. Resume with the same configuration and inputs to keep the saved data position.

Checkpoints are saved to `models/<run_name>/checkpoint-*/` with the final export at `models/<run_name>/final`.

## Ablation experiments

The ablation runner trains leave-one-out configurations:

```bash
python run_ablation_v2.py --config no_pfam
python run_ablation_v2.py --config no_afdb
python run_ablation_v2.py --config no_stringdb
python run_ablation_v2.py --config no_hardneg
python run_ablation_v2.py --config no_dms
python run_ablation_v2.py --config proportional
```

## Benchmarking

Evaluate any model on 23+ downstream tasks:

```bash
# Fast mode (core tasks, capped samples)
python protein_benchmark_suite.py -m facebook/esm2_t12_35M_UR50D

# Full suite (all tasks)
python protein_benchmark_suite.py -m models/protsent_35m/final --no-fast

# KNN probe on the test split
python protein_benchmark_suite.py -m models/protsent_35m/final --probe_type knn --eval_split test --no-fast

# SCOPe-40 retrieval (opt-in)
python protein_benchmark_suite.py -m models/protsent_35m/final -t scope40_retrieval

# Compare two models
python protein_benchmark_suite.py --compare \
  --compare_model1 results/baseline_bench \
  --compare_model2 results/protsent_bench
```

### Benchmark tasks (23 used in paper)

| Category | Tasks |
|---|---|
| Binary (8) | PPI, solubility, peptide-HLA, metal ion binding, signal peptide, neuropeptide, binary subcellular localization, material production |
| Multiclass (4) | Remote homology (fold), subcellular localization, antibiotic resistance, temperature stability |
| Multilabel (1) | EC classification |
| Regression (10) | Variant effect (GB1), fluorescence, stability, thermostability, optimal pH, enzyme catalytic efficiency, cloning, beta-lactamase, AAV fitness, RhlA mutations |

## Few-shot evaluation

```bash
python protein_benchmark_suite.py \
  -m models/protsent_35m/final \
  --probe_type knn \
  --max_samples 100 \
  -t remote_homology fluorescence ec_classification
```

## Late interaction (ColBERT-style MaxSim)

An experimental second scoring mode: instead of comparing two mean-pooled vectors,
keep one vector per residue and score a pair by MaxSim — for each query residue take
its best match in the document, then sum. Built on Sentence Transformers v6
(`MultiVectorEncoder`), sharing the same backbone and the same dc40 pair corpus as
ordinary ProtSent training, so any late-trained model also exports a normal
mean-pooled "dense view" that every existing benchmark can consume unchanged.

```bash
# Continue an existing ProtSent model with a residue-level contrastive objective
python train_late_interaction.py \
  --model GrimSqueaker/ProtSent-V2-35M \
  --files /storage/users/ddofer/data/protsent-data-dc40/{pfam_sorted,afdb_sorted,stringdb_train_15M}.parquet \
  --output_dir models/late_interaction/protsent_late \
  --proj_dim 128 --max_steps 18219

# SCOPe-40 all-vs-all: dense cosine vs zero-shot MaxSim vs trained MaxSim
python late_interaction_eval.py scope --models models/late_interaction/protsent_late/late

# The long-run queue (survives disconnect; idempotent; --resume)
QUEUES="p q" ./run_experiment_queue.sh start
./run_experiment_queue.sh status
```

Outputs land in `--output_dir` as `late/` (the multi-vector model), `dense_view/`
(its mean-pooled equivalent), `step0/` (both, before training, as a parity control),
plus `runtime.json` and `train_log.csv`.

**Defaults.** `--proj_dim 128` — on ProtSent-V2-35M it beats 64-D and beats scoring the native
residues (+.0074 superfamily over native, CI clear of zero). Two caveats: the 64-D and 128-D arms
differ in optimizer steps as well as width (2,000x256 vs 4,000x128), so width and update count are
confounded; and on vanilla ESM-2 the ordering reverses — there 64-D beats native residues by
+.0766. Tested on one init and one benchmark. `--attn_implementation auto`
tries flash, falls back to sdpa, and records which it got in `runtime.json`. `--compile` is 1.14x
faster under 2-way DDP. Weights stay **fp32** with bf16 autocast and TF32 matmuls — flash needs
half-precision *activations*, not half-precision weights, and loading in bf16 puts AdamW's
parameters there, where a 1e-5 update rounds to nothing (it froze 97.6% of one backbone before it
was caught). `kernels` must be `0.15.2 <= v < 0.16` or flash silently falls back. FastPLM
checkpoints (`Synthyra/*`) always take sdpa.

After any environment change, check the backend a run actually got, and check it is training:

```bash
python validate_run.py models/late_interaction/<run>   # dtype + loss + drift from step0
```

Results, method notes and the caveats that go with them:
[`results/late_interaction/RESULTS.md`](results/late_interaction/RESULTS.md).

## Tests

```bash
pytest tests/ -m "not slow"
```

## Project structure

```
protein_pipeline.py          # Main training entry point
data_prep.py                 # Dataset download and preprocessing
protein_benchmark_suite.py   # Benchmark evaluation suite
run_ablation_v2.py           # Ablation experiment runner
model_utils.py               # Model compatibility utilities
benchmark_tasks.py           # Task definitions and configs
benchmark_utils.py           # Shared benchmark helpers
attention_pooling.py         # Custom pooling modules
benchmark_comparison.py      # Model comparison utilities
benchmark_relative_plot.py   # Relative performance plots
benchmark_ablation_report.py # Ablation summary generation
benchmark_plotting.py        # Shared plot helpers
umap_visualization.py        # UMAP embedding visualization
ablation_optuna_search.py    # Hyperparameter search
static_guide.py              # Static embedding guide helpers
late_interaction.py          # ColBERT/MaxSim encoder, scoring and SCOPe metrics
train_late_interaction.py    # Late-interaction contrastive training
late_interaction_eval.py     # SCOPe / CATH / few-shot evaluation for late models
run_experiment_queue.sh      # Resumable, disconnect-proof training queue
run_late_bench.sh            # Pooled benchmarks over each arm's dense view
snapshot_checkpoints.sh      # Keeps weights-only checkpoint copies for the curve
validate_run.py              # Is a run's backbone actually moving? (dtype/loss/drift)
watch_validation.sh          # Runs validate_run.py per arm as checkpoints appear
run_after_training.sh        # Waits for the arms, then benchmarks them (SCOPe/CATH/pooled/PGym)
build_late_results.py        # Regenerates results/late_interaction/RESULTS.md from the CSVs
pyproject.toml               # Dependencies and project config
tests/                       # Unit and integration tests
data/                        # Small metadata files (large data is generated)
```

## Citation

```bibtex
@article{ofer2025protsent,
  title={ProtSent: Protein Sentence Transformers},
  author={Ofer, Dan and Perets, Oriel and Linial, Michal and Rappoport, Nadav},
  journal={arXiv preprint arXiv:2605.06830},
  year={2025},
  url={https://arxiv.org/abs/2605.06830}
}
```

## License

MIT
