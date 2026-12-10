"""Interleave AFDB symmetric ranking and UniRef50 MLM on one native ESM-C encoder."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import signal
import tempfile
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("HF_HOME", "/storage/models/hf_home")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pyarrow.parquet as pq
import sentence_transformers
import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from safetensors.torch import load_model, save_model
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
    MultipleNegativesRankingLoss,
)
from sentence_transformers.sentence_transformer.modules import Pooling
from sentence_transformers.util import cos_sim
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from transformers import EsmcForMaskedLM, EsmcTokenizer

LOG = logging.getLogger("foundation")
PAIR_COLUMNS = (
    "sequence_a",
    "sequence_b",
    "group_id",
    "pair_id",
    "afdb50_a",
    "afdb50_b",
)
OPTIONAL_PAIR_COLUMNS = {"afdb50_a", "afdb50_b"}
MLM_COLUMNS = ("sequence", "id")
NON_RESIDUE = re.compile("[^ACDEFGHIKLMNPQRSTVWYBXUZO]")


def residue_mask(features):
    # IDs 4 through 28 are the amino acid entries in the fixed ESM-C vocabulary.
    ids = features["input_ids"]
    return features["attention_mask"].bool() & (ids >= 4) & (ids <= 28)


def mean_residues(hidden, mask):
    return (hidden * mask.unsqueeze(-1)).sum(dim=1, dtype=torch.float32) / mask.sum(
        dim=1, keepdim=True
    ).clamp_min(1)


class ResidueMeanPooling(Pooling):
    """Use the same pooled features for standard SentenceTransformer.encode."""

    def forward(self, features, **kwargs):
        mask = residue_mask(features)
        features["sentence_embedding"] = mean_residues(
            features["token_embeddings"], mask
        )
        return features


class ProteinFoundation(nn.Module):
    """Native masked LM with a residue-only mean and optional residual search map."""

    def __init__(self, mlm: EsmcForMaskedLM, tokenizer: EsmcTokenizer, projected: bool):
        super().__init__()
        self.mlm = mlm
        self.tokenizer = tokenizer
        width = mlm.config.hidden_size
        self.projection = (
            nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            if projected
            else None
        )
        if self.projection is not None:
            nn.init.zeros_(self.projection[-1].weight)
            nn.init.zeros_(self.projection[-1].bias)

    @property
    def device(self):
        return self.mlm.device

    def __getitem__(self, index):
        # ST GradCache inspects the first module before the trainer attaches DDP.
        if index != 0:
            raise IndexError(index)
        return self.mlm.esmc

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", attention="sdpa", projected=None):
        path = Path(path)
        mlm, loading = EsmcForMaskedLM.from_pretrained(
            path,
            attn_implementation=attention,
            dtype=torch.float32,
            output_loading_info=True,
        )
        for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
            if loading.get(key):
                raise RuntimeError(
                    f"Native ESM-C loading reported {key}: {loading[key]}"
                )
        # Hub metadata from before native ESM-C shipped names a separate remote model.
        if hasattr(mlm.config, "auto_map"):
            del mlm.config.auto_map
        projection_path = path / "projection.safetensors"
        if projected is None:
            projected = projection_path.is_file()
        model = cls(mlm, EsmcTokenizer.from_pretrained(path), projected)
        if projection_path.is_file():
            if model.projection is None:
                raise ValueError(f"Checkpoint {path} contains a search projection")
            load_model(model.projection, projection_path)
        return model.to(device)

    def tokenize(self, sequences, *, max_tokens):
        return dict(
            self.tokenizer(
                list(sequences),
                padding=True,
                truncation=True,
                max_length=max_tokens,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
        )

    def readouts(self, features):
        hidden = self.mlm.esmc(**features).last_hidden_state
        mask = residue_mask(features)
        pooled = mean_residues(hidden, mask)
        search = (
            pooled
            if self.projection is None
            else pooled + self.projection(pooled).float()
        )
        return {
            "feature_embedding": pooled,
            "search_embedding": search,
            "residue_embeddings": hidden,
            "residue_mask": mask,
        }

    def forward(self, features, masked_indices=None):
        if masked_indices is not None:
            hidden = self.mlm.esmc(**features).last_hidden_state
            return self.mlm.lm_head(hidden.flatten(0, 1)[masked_indices])
        if isinstance(features, list):
            # One DDP forward for both towers, with separate padding widths.
            return [self.readouts(column)["search_embedding"] for column in features]
        return {"sentence_embedding": self.readouts(features)["search_embedding"]}


class ParquetRows:
    """Resume by physical row position without scanning past Parquet row groups."""

    def __init__(self, paths, columns, offset=0):
        self.paths = paths
        self.columns = columns
        self.offset = offset
        self.rows = self._read(offset)

    def _read(self, skip):
        for path in self.paths:
            file = pq.ParquetFile(path)
            if skip >= file.metadata.num_rows:
                skip -= file.metadata.num_rows
                continue
            first = 0
            while skip >= file.metadata.row_group(first).num_rows:
                skip -= file.metadata.row_group(first).num_rows
                first += 1
            columns = [
                name
                for name in self.columns
                if name in file.schema_arrow.names or name not in OPTIONAL_PAIR_COLUMNS
            ]
            for batch in file.iter_batches(
                batch_size=8192,
                row_groups=list(range(first, file.num_row_groups)),
                columns=columns,
            ):
                if skip >= batch.num_rows:
                    skip -= batch.num_rows
                    continue
                if skip:
                    batch = batch.slice(skip)
                    skip = 0
                values = {name: batch.column(name).to_pylist() for name in columns}
                yield from zip(
                    *(
                        values[name] if name in values else [None] * batch.num_rows
                        for name in self.columns
                    ),
                    strict=True,
                )

    def next(self):
        row = next(self.rows)
        self.offset += 1
        return row


def clean(sequence):
    return NON_RESIDUE.sub("X", sequence.upper())


def pair_batch(rows, pending, size, max_tokens, *, distinct_clusters=False):
    """Keep colliding rows for later; drop pairs identical after model truncation."""
    batch = []
    deferred = []
    groups = set()
    seen_sequences = set()
    seen_clusters = set()
    pending = deque(pending)
    skipped = 0
    clipped = 0
    max_residues = max_tokens - 2
    while len(batch) < size:
        try:
            row = pending.popleft() if pending else rows.next()
        except StopIteration:
            return None, [], 0, 0
        a, b, group, pair_id, *clusters = row
        was_clipped = max(len(a), len(b)) > max_residues
        a, b = clean(a[:max_residues]), clean(b[:max_residues])
        if not a or not b or a == b:
            skipped += 1
            continue
        if (
            group in groups
            or a in seen_sequences
            or b in seen_sequences
            or (distinct_clusters and not seen_clusters.isdisjoint(clusters))
        ):
            deferred.append(row)
            continue
        groups.add(group)
        seen_sequences.update((a, b))
        if distinct_clusters:
            seen_clusters.update(cluster for cluster in clusters if cluster)
        batch.append((a, b, group, pair_id, *clusters))
        clipped += was_clipped
    return batch, deferred + list(pending), skipped, clipped


def row_width(sequence):
    return (len(sequence) + 9) // 8 * 8


def mlm_window(sequence, row_id, max_residues, seed):
    if len(sequence) <= max_residues:
        return sequence
    digest = hashlib.blake2b(f"{seed}:{row_id}".encode(), digest_size=8).digest()
    start = int.from_bytes(digest, "big") % (len(sequence) - max_residues + 1)
    return sequence[start : start + max_residues]


def mlm_batches(rows, pending, tokens, max_padded, max_tokens, min_rows, seed):
    """Form length buckets from a fixed-size lookahead, preserving unused rows on resume."""
    pending = deque(pending)
    batches = []
    while tokens > 0:
        if len(pending) < min_rows:
            pool = []
            for _ in range(2048):
                try:
                    sequence, row_id = rows.next()
                except StopIteration:
                    break
                if sequence:
                    pool.append((clean(sequence), row_id))
            if len(pool) + len(pending) < min_rows:
                return None, []
            pool.sort(key=lambda row: row_width(row[0][: max_tokens - 2]))
            # Shuffle contiguous length buckets. Preserve the tail so every rank has rows.
            chunks = [pool[i : i + 128] for i in range(0, len(pool), 128)]
            if len(chunks) > 1 and len(chunks[-1]) < min_rows:
                chunks[-2].extend(chunks.pop())
            random.Random(seed + rows.offset).shuffle(chunks)
            pending.extend(row for chunk in chunks for row in chunk)
        batch = []
        widest = 0
        while pending:
            sequence, row_id = pending[0]
            sequence = mlm_window(sequence, row_id, max_tokens - 2, seed)
            width = max(widest, row_width(sequence))
            if len(batch) >= min_rows and (
                width * (len(batch) + 1) > max_padded
                or (tokens <= 0 and len(pending) >= min_rows)
            ):
                break
            pending.popleft()
            batch.append((sequence, row_id))
            widest = width
            tokens -= len(sequence)
        if len(batch) < min_rows:
            return None, []
        batches.append(batch)
    return batches, list(pending)


def mask_for_mlm(features, model, generator):
    """Select 15% of residues and replace all selected positions with <mask>."""
    ids = features["input_ids"]
    valid = residue_mask(features)
    noise = torch.rand(ids.shape, generator=generator)
    selected = (noise < 0.15) & valid
    # A sequence with no draw still contributes one target, even in a short smoke batch.
    lowest = noise.masked_fill(~valid, torch.inf).argmin(dim=1, keepdim=True)
    selected.scatter_(1, lowest, valid.gather(1, lowest))
    indices = selected.flatten().nonzero().flatten()
    target = ids.flatten()[indices]
    weights = selected.sum(dim=1).reciprocal()[indices // ids.size(1)]
    masked = ids.masked_fill(selected, model.tokenizer.mask_token_id)
    return {**features, "input_ids": masked}, indices, target, weights


def fp32_cosine(a, b):
    with torch.autocast(a.device.type, enabled=False):
        return cos_sim(a.float(), b.float())


def padded_pair_positions(columns, mini_batch_size):
    if not mini_batch_size:
        return sum(column["input_ids"].numel() for column in columns)
    padded = 0
    for column in columns:
        lengths = column["attention_mask"].sum(dim=1).tolist()
        for start in range(0, len(lengths), mini_batch_size):
            chunk = lengths[start : start + mini_batch_size]
            # ST GradCache trims the right-padding columns in each encoder call.
            padded += max(chunk) * len(chunk)
    return padded


def profile_attention(model, features):
    with (
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile,
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        model(features)
    return sorted(
        {
            event.key
            for event in profile.key_averages()
            if any(
                term in event.key.lower()
                for term in ("scaled_dot_product", "flash_attn", "flashattention")
            )
        }
    )


def files_for(patterns):
    files = sorted(
        {
            str(Path(name).resolve())
            for pattern in patterns
            for name in glob.glob(pattern)
        }
    )
    if not files:
        raise FileNotFoundError(f"No Parquet shards match {patterns}")
    return files


def manifest(paths):
    return [
        [path, Path(path).stat().st_size, Path(path).stat().st_mtime_ns]
        for path in paths
    ]


def ordered_manifest(current, previous):
    by_name = {entry[0]: entry for entry in current}
    for saved in previous:
        if by_name.pop(saved[0], None) != saved:
            raise ValueError(
                f"Previously visible shard changed or disappeared: {saved[0]}"
            )
    return previous + list(by_name.values())


def input_manifests(args, rank, world_size):
    data = [None]
    if rank == 0:
        pair_files = files_for(args.pairs)
        if any(Path(path).name.startswith("pairs-cross-") for path in pair_files):
            # Mix the new cross-cluster draw with the other incoming shards.
            # ordered_manifest preserves the saved stream and its read cursor.
            random.Random(args.seed).shuffle(pair_files)
        data[0] = manifest(pair_files), manifest(files_for(args.mlm))
    if world_size > 1:
        dist.broadcast_object_list(data)
    return data[0]


def average(value, world_size):
    result = value.detach().float().clone()
    if world_size > 1:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
        result /= world_size
    return float(result)


def emit(**event):
    LOG.info("%s", json.dumps(event, sort_keys=True))


def write_status(args, **status):
    if args.benchmark:
        return
    status_file = args.output_dir / "status.json"
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=".status-", dir=args.output_dir, delete=False
    ) as pending_status:
        json.dump(status, pending_status, indent=2)
        pending_status.write("\n")
        os.fchmod(pending_status.fileno(), 0o640)
    os.replace(pending_status.name, status_file)


def save_checkpoint(model, optimizer, state, args):
    output = args.output_dir
    final = output / f"checkpoint-{state['step']:08d}"
    if final.exists():
        raise FileExistsError(f"Checkpoint already exists: {final}")
    tmp = Path(tempfile.mkdtemp(prefix=".checkpoint-", dir=output))
    try:
        model.mlm.save_pretrained(tmp)
        model.tokenizer.save_pretrained(tmp)
        (tmp / "modules.json").write_text(
            json.dumps(
                [
                    {
                        "idx": 0,
                        "name": "0",
                        "path": "",
                        "type": "sentence_transformers.base.modules.transformer.Transformer",
                    },
                    {
                        "idx": 1,
                        "name": "1",
                        "path": "1_Pooling",
                        "type": "campaign.train_foundation.ResidueMeanPooling",
                    },
                ],
                indent=2,
            )
            + "\n"
        )
        (tmp / "sentence_bert_config.json").write_text(
            json.dumps(
                {
                    "processor_kwargs": {"model_max_length": args.max_tokens},
                    "unpad_inputs": False,
                },
                indent=2,
            )
            + "\n"
        )
        pooling_path = tmp / "1_Pooling"
        pooling_path.mkdir()
        ResidueMeanPooling(model.mlm.config.hidden_size).save(str(pooling_path))
        if model.projection is not None:
            save_model(model.projection, tmp / "projection.safetensors")
        torch.save(
            {**state, "optimizer": optimizer.state_dict()}, tmp / "trainer_state.pt"
        )
        (tmp / "readouts.json").write_text(
            json.dumps(
                {
                    "feature_embedding": "mean of last-layer residue embeddings",
                    "sentence_transformer_encode": "feature_embedding",
                    "search_embedding": "feature_embedding plus trained residual projection"
                    if model.projection is not None
                    else "feature_embedding",
                    "residue_embeddings": "last layer with residue_mask",
                    "mlm": "native pretrained EsmcForMaskedLM head continued on UniRef50",
                    "max_tokens": args.max_tokens,
                    "step": state["step"],
                    "pair_tokens": state["pair_tokens"],
                    "mlm_tokens": state["mlm_tokens"],
                },
                indent=2,
            )
            + "\n"
        )
        for weight_file in tmp.glob("*.safetensors"):
            weight_file.chmod(0o640)
        tmp.chmod(0o750)
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp)
        raise
    emit(event="checkpoint", path=str(final), step=state["step"])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--pairs", nargs="+", required=True)
    parser.add_argument("--mlm", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("direct", "projected"), default="projected")
    parser.add_argument("--global-pairs", type=int, default=672)
    parser.add_argument(
        "--weight-in-batch-negatives",
        action="store_true",
        help="Upweight higher-cosine in-batch negatives and prevent AFDB50 cluster collisions",
    )
    parser.add_argument(
        "--resize-pair-batch",
        action="store_true",
        help="Start a continuation with a different global pair count while retaining the optimizer and data cursor",
    )
    parser.add_argument(
        "--mlm-tokens",
        type=int,
        default=131_072,
        help="Global padded input budget per masked update",
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--cached-minibatch", type=int, default=0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Absolute number of complete pair cycles, zero for no step limit",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=0,
        help="Wall time until a clean checkpoint, zero for no time limit",
    )
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Time training without writing checkpoints",
    )
    parser.add_argument(
        "--profile-attention",
        action="store_true",
        help="Record attention dispatch separately from timing",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup-tokens", type=int, default=15_000_000)
    parser.add_argument(
        "--schedule-tokens",
        type=int,
        default=0,
        help="Per-source tokens at end of LR decay",
    )
    parser.add_argument(
        "--decay-tokens",
        type=int,
        default=0,
        help="Length of final LR decay in per-source tokens",
    )
    return parser.parse_args()


def set_lr(optimizer, args, tokens):
    warmup = min(1.0, (tokens + 1) / max(1, args.warmup_tokens))
    decay = 1.0
    if args.decay_tokens:
        remaining = min(
            1.0, max(0.0, (args.schedule_tokens - tokens) / args.decay_tokens)
        )
        decay = 0.1 + 0.9 * (1 - math.cos(math.pi * remaining)) / 2
    lr = args.lr * warmup * decay
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def train(args, rank, world_size, device):
    start = time.monotonic()
    if args.global_pairs < 2 or args.global_pairs % world_size:
        raise ValueError(
            "--global-pairs must be at least 2 and divisible by the world size"
        )
    if args.max_tokens % 8 or args.max_tokens < 8:
        raise ValueError("--max-tokens must be a positive multiple of eight")
    if args.mlm_tokens < args.max_tokens * world_size:
        raise ValueError(
            "--mlm-tokens must fit at least one maximum-length sequence per rank"
        )
    if args.cached_minibatch and args.gradient_checkpointing:
        raise ValueError("Choose gradient caching or activation checkpointing")
    if (
        args.decay_tokens
        and args.schedule_tokens < args.decay_tokens + args.warmup_tokens
    ):
        raise ValueError("LR decay must start after warmup")
    if args.log_every < 1 or args.save_every < 1:
        raise ValueError("Checkpoint and log intervals must be positive")
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    torch.manual_seed(args.seed)
    pair_manifest, mlm_manifest = input_manifests(args, rank, world_size)
    state = {
        "step": 0,
        "pair_tokens": 0,
        "mlm_tokens": 0,
        "pair_offset": 0,
        "mlm_offset": 0,
        "pair_pending": [],
        "mlm_pending": [],
        "pair_manifest": pair_manifest,
        "mlm_manifest": mlm_manifest,
        "seed": args.seed,
        "arm": args.arm,
        "global_pairs": args.global_pairs,
        "mlm_toks_per_batch": args.mlm_tokens,
        "base_model": str(args.base_model.resolve()),
        "cross_cluster_pairs": 0,
        "same_cluster_pairs": 0,
        "invalid_pairs": 0,
        "clipped_pairs": 0,
    }
    resume_state = None
    if args.resume:
        if (
            args.arm == "projected"
            and not (args.resume / "projection.safetensors").is_file()
        ):
            raise FileNotFoundError(f"Missing trained projection in {args.resume}")
        resume_state = torch.load(
            args.resume / "trainer_state.pt", map_location="cpu", weights_only=True
        )
        # The padded MLM minibatch size can follow the available GPU memory.
        # One optimizer step still averages over all sequences in the cycle.
        if (
            resume_state["global_pairs"] != args.global_pairs
            and not args.resize_pair_batch
        ):
            raise ValueError(
                "Cannot change global_pairs across resume without --resize-pair-batch"
            )
        for key in ("seed", "arm", "base_model"):
            if resume_state[key] != state[key]:
                raise ValueError(f"Cannot change {key} across resume")
        for key in ("pair_manifest", "mlm_manifest"):
            state[key] = ordered_manifest(state[key], resume_state[key])
        for key in (
            "step",
            "pair_tokens",
            "mlm_tokens",
            "pair_offset",
            "mlm_offset",
            "pair_pending",
            "mlm_pending",
            "cross_cluster_pairs",
            "same_cluster_pairs",
            "invalid_pairs",
            "clipped_pairs",
        ):
            state[key] = resume_state.get(key, state[key])
    model = ProteinFoundation.from_checkpoint(
        args.resume or args.base_model,
        device=device,
        attention=args.attention,
        projected=args.arm == "projected",
    ).train()
    if args.max_tokens > model.mlm.config.max_position_embeddings:
        raise ValueError("--max-tokens exceeds the ESM-C context")
    if args.gradient_checkpointing:
        model.mlm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    network = model
    if world_size > 1:
        network = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            forward_sync_buffers=False,
            gradient_as_bucket_view=True,
        )
    loss_kwargs = {
        "directions": ("query_to_doc", "doc_to_query"),
        "partition_mode": "per_direction",
        "gather_across_devices": world_size > 1,
        "similarity_fct": fp32_cosine,
    }
    if args.weight_in_batch_negatives:
        loss_kwargs.update(hardness_mode="in_batch_negatives", hardness_strength=1.0)
    if args.cached_minibatch:
        ranking = CachedMultipleNegativesRankingLoss(
            model, mini_batch_size=args.cached_minibatch, **loss_kwargs
        )
        ranking.model = network
    else:
        ranking = MultipleNegativesRankingLoss(network, **loss_kwargs)
    decayed, no_decay = [], []
    for param in model.parameters():
        (decayed if param.ndim > 1 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decayed}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )
    if resume_state is not None:
        optimizer.load_state_dict(resume_state.pop("optimizer"))
        del resume_state

    def readers():
        return (
            ParquetRows(
                [entry[0] for entry in state["pair_manifest"]],
                PAIR_COLUMNS,
                state["pair_offset"],
            ),
            ParquetRows(
                [entry[0] for entry in state["mlm_manifest"]],
                MLM_COLUMNS,
                state["mlm_offset"],
            ),
        )

    def refresh_shards(source):
        pair_input, mlm_input = input_manifests(args, rank, world_size)
        updates = {
            "pair_manifest": ordered_manifest(pair_input, state["pair_manifest"]),
            "mlm_manifest": ordered_manifest(mlm_input, state["mlm_manifest"]),
        }
        if updates[source] == state[source]:
            return False
        state.update(updates)
        if rank == 0:
            emit(
                event="shards_added",
                pair_shards=len(updates["pair_manifest"]),
                mlm_shards=len(updates["mlm_manifest"]),
            )
        return True

    pairs, mlm = readers()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stop_marker = args.output_dir / ".stop"
    if rank == 0:
        write_status(args, reason="running", step=state["step"])
        emit(
            event="start",
            config={
                name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items()
            },
            ranks=world_size,
            pair_offset=state["pair_offset"],
            mlm_offset=state["mlm_offset"],
            native_attention=model.mlm.config._attn_implementation,
            torch=torch.__version__,
            transformers=transformers.__version__,
            sentence_transformers=sentence_transformers.__version__,
        )
    previous_save = initial_step = state["step"]
    last_checkpoint = str(args.resume) if args.resume else None
    times = []
    reason = "step_limit"
    while not args.steps or state["step"] < args.steps:
        should_stop = (
            stop
            or stop_marker.exists()
            or (args.hours and time.monotonic() - start >= args.hours * 3600)
        )
        if world_size > 1:
            flag = torch.tensor(int(bool(should_stop)), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            should_stop = bool(flag.item())
        if should_stop:
            reason = "time_or_signal"
            break
        batch_start = time.monotonic()
        batch, pair_pending, skipped, clipped = pair_batch(
            pairs,
            state["pair_pending"],
            args.global_pairs,
            args.max_tokens,
            distinct_clusters=args.weight_in_batch_negatives,
        )
        if batch is None:
            if refresh_shards("pair_manifest"):
                pairs, mlm = readers()
                continue
            reason = "pairs_exhausted"
            break
        pair_tokens = sum(len(a) + len(b) for a, b, *_ in batch)
        masked_batches, mlm_pending = mlm_batches(
            mlm,
            state["mlm_pending"],
            state["pair_tokens"] + pair_tokens - state["mlm_tokens"],
            args.mlm_tokens,
            args.max_tokens,
            world_size,
            args.seed,
        )
        if masked_batches is None:
            if refresh_shards("mlm_manifest"):
                pairs, mlm = readers()
                continue
            reason = "mlm_exhausted"
            break

        sorted_pairs = sorted(
            batch,
            key=lambda row: (
                max(len(row[0]), len(row[1])),
                min(len(row[0]), len(row[1])),
            ),
        )
        # Serpentine assignment balances long inputs across ranks and keeps adjacent lengths within cached chunks.
        local = [
            row
            for i, row in enumerate(sorted_pairs)
            if (
                i % world_size
                if i // world_size % 2 == 0
                else world_size - 1 - i % world_size
            )
            == rank
        ]
        features = [
            model.tokenize(sequences, max_tokens=args.max_tokens)
            for sequences in zip(*[row[:2] for row in local], strict=True)
        ]
        pair_padded = padded_pair_positions(features, args.cached_minibatch)
        features = [{k: v.to(device) for k, v in column.items()} for column in features]
        if (
            args.profile_attention
            and state["step"] == initial_step
            and device.type == "cuda"
        ):
            if rank == 0:
                count = args.cached_minibatch or len(local)
                operations = profile_attention(
                    model, {k: v[:count] for k, v in features[0].items()}
                )
                emit(event="attention_dispatch", operations=operations)
            if world_size > 1:
                dist.barrier()
            batch_start = time.monotonic()
        lr = set_lr(
            optimizer,
            args,
            min(state["pair_tokens"], state["mlm_tokens"]) + pair_tokens,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            if args.cached_minibatch:
                pair_loss = ranking(features, None)
            else:
                pair_loss = ranking.compute_loss_from_embeddings(
                    network(features), None
                )
        # GradCache replays the encoder in its backward hook and needs the same autocast as the first pass.
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=bool(args.cached_minibatch and device.type == "cuda"),
        ):
            pair_loss.backward()
        pair_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        pair_time = time.monotonic() - batch_start

        mlm_loss_values = []
        mlm_padded = 0
        mlm_tokens = 0
        mlm_sequences = sum(map(len, masked_batches))
        optimizer.zero_grad(set_to_none=True)
        for index, sequences in enumerate(masked_batches):
            local = sorted(sequences, key=lambda row: len(row[0]))[rank::world_size]
            features = model.tokenize(
                [sequence for sequence, _ in local], max_tokens=args.max_tokens
            )
            mlm_padded += features["input_ids"].numel()
            seed = int.from_bytes(
                hashlib.blake2b(
                    f"{args.seed}:{state['step']}:{len(mlm_loss_values)}:{rank}".encode(),
                    digest_size=8,
                ).digest(),
                "big",
            )
            inputs, indices, targets, weights = mask_for_mlm(
                features, model, torch.Generator().manual_seed(seed)
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            sync = (
                network.no_sync()
                if world_size > 1 and index + 1 < len(masked_batches)
                else nullcontext()
            )
            with sync:
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    logits = network(inputs, indices.to(device))
                mlm_loss = (
                    (
                        F.cross_entropy(
                            logits.float(), targets.to(device), reduction="none"
                        )
                        * weights.to(device)
                    ).sum()
                    * world_size
                    / mlm_sequences
                )
                mlm_loss.backward()
            mlm_loss_values.append(mlm_loss.detach())
            mlm_tokens += sum(len(sequence) for sequence, _ in sequences)
        if masked_batches:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()

        step = state["step"] + 1
        state.update(
            step=step,
            pair_tokens=state["pair_tokens"] + pair_tokens,
            mlm_tokens=state["mlm_tokens"] + mlm_tokens,
            pair_offset=pairs.offset,
            mlm_offset=mlm.offset,
            pair_pending=pair_pending,
            mlm_pending=mlm_pending,
        )
        state["cross_cluster_pairs"] += sum(
            a is not None and b is not None and a != b for *_, a, b in batch
        )
        state["same_cluster_pairs"] += sum(
            a is not None and b is not None and a == b for *_, a, b in batch
        )
        state["invalid_pairs"] += skipped
        state["clipped_pairs"] += clipped
        elapsed = time.monotonic() - batch_start
        times.append(elapsed)
        if step == 1 or step % args.log_every == 0:
            mean_pair_loss = average(pair_loss, world_size)
            mean_mlm_loss = (
                average(torch.stack(mlm_loss_values).sum(), world_size)
                if mlm_loss_values
                else None
            )
            padded = torch.tensor([pair_padded, mlm_padded], device=device)
            if world_size > 1:
                dist.all_reduce(padded, op=dist.ReduceOp.SUM)
            peak = (
                torch.tensor(
                    [
                        torch.cuda.max_memory_allocated(device),
                        torch.cuda.max_memory_reserved(device),
                    ],
                    device=device,
                )
                if device.type == "cuda"
                else torch.zeros(2, dtype=torch.long, device=device)
            )
            if world_size > 1:
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if rank == 0:
                p50, p95 = (float(torch.tensor(times).quantile(q)) for q in (0.5, 0.95))
                ids = "\n".join(row[3] for row in batch)
                emit(
                    event="progress",
                    step=step,
                    pair_loss=mean_pair_loss,
                    mlm_loss=mean_mlm_loss,
                    lr=lr,
                    pair_grad_norm=float(pair_norm),
                    pair_tokens=state["pair_tokens"],
                    cross_cluster_pairs=state["cross_cluster_pairs"],
                    same_cluster_pairs=state["same_cluster_pairs"],
                    invalid_pairs=state["invalid_pairs"],
                    clipped_pairs=state["clipped_pairs"],
                    clipped_pairs_this_cycle=clipped,
                    mlm_tokens=state["mlm_tokens"],
                    pair_padded=int(padded[0]),
                    mlm_padded=int(padded[1]),
                    pair_residues_per_second=pair_tokens / pair_time,
                    mlm_residues_per_second=mlm_tokens / max(1e-9, elapsed - pair_time),
                    cycle_p50_seconds=p50,
                    cycle_p95_seconds=p95,
                    peak_allocated_bytes=int(peak[0]),
                    peak_reserved_bytes=int(peak[1]),
                    pairs_offset=pairs.offset,
                    mlm_offset=mlm.offset,
                    global_pair_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                )
            times.clear()

        if not args.benchmark and step % args.save_every == 0:
            if rank == 0:
                save_checkpoint(model, optimizer, state, args)
                last_checkpoint = str(args.output_dir / f"checkpoint-{step:08d}")
            if world_size > 1:
                dist.barrier()
            previous_save = step
    if not args.benchmark and state["step"] > previous_save and rank == 0:
        save_checkpoint(model, optimizer, state, args)
        last_checkpoint = str(args.output_dir / f"checkpoint-{state['step']:08d}")
    if world_size > 1:
        dist.barrier()
    advanced_steps = state["step"] - initial_step
    if rank == 0:
        status = {
            "reason": reason,
            "step": state["step"],
            "advanced_steps": advanced_steps,
            "pair_tokens": state["pair_tokens"],
            "mlm_tokens": state["mlm_tokens"],
            "checkpoint": last_checkpoint,
        }
        write_status(args, **status)
        emit(event="stop", **status)
    if not advanced_steps:
        raise RuntimeError(f"No new training cycles: {reason}")
    if args.steps and state["step"] < args.steps:
        raise RuntimeError(
            f"Saved partial stage at cycle {state['step']} of {args.steps}: {reason}. "
            "Resume this checkpoint to complete the requested stage."
        )


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", force=True
    )
    for name in (
        "httpx",
        "httpcore",
        "huggingface_hub",
        "urllib3",
        "filelock",
        "fsspec",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, rank, world_size, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
