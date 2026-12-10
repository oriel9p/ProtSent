"""Fixed development probes for ProtSent's native ESM-C checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from datasets import load_from_disk
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bootstrap_ci import per_query_metrics
from campaign.train_foundation import (
    NON_RESIDUE,
    ProteinFoundation,
    mean_residues,
    residue_mask,
)

PROTBENCH = Path(os.environ.get("PROTBENCH_DIR", ROOT.parent / "ProtBench"))
sys.path.insert(0, str(PROTBENCH))
from protein_benchmark_suite import make_probe_model

MAX_TOKENS = 512
SOLUBILITY_REVISION = "f5d61354d710c003848c74434f604ebf57f7208e"


class LegacyReference:
    """Read the published ProtSent-300M encoder with the same residue-only mean."""

    projection = None

    def __init__(self, path, device):
        self.model, info = AutoModel.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
            if info.get(key):
                raise RuntimeError(
                    f"Archived ESM-C loading reported {key}: {info[key]}"
                )
        self.model.to(device).eval()
        self.device = self.model.device

    def tokenize(self, sequences, *, max_tokens):
        return self.model.tokenizer(
            list(sequences),
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        )

    def readouts(self, features):
        hidden = self.model(**features, return_dict=True).last_hidden_state
        mask = residue_mask(features)
        return {
            "feature_embedding": mean_residues(hidden, mask),
            "residue_embeddings": hidden,
            "residue_mask": mask,
        }


def encoded_sequence(raw):
    return NON_RESIDUE.sub("X", "".join(raw.split()).upper())[: MAX_TOKENS - 2]


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read_split(task, split):
    if task == "solubility":
        cache = Path(os.environ.get("HF_HOME", "/storage/models/hf_home")) / "hub"
        snapshot = (
            cache
            / "datasets--proteinea--solubility"
            / "snapshots"
            / SOLUBILITY_REVISION
        )
        suffix = {"train": "training", "validation": "validation", "test": "testing"}[
            split
        ]
        with (snapshot / f"solubility_{suffix}.csv").open() as handle:
            for row in csv.DictReader(handle):
                yield (
                    encoded_sequence(row["sequences"]),
                    None if split == "test" else int(row["labels"]),
                )
    else:
        dataset = load_from_disk(str(PROTBENCH / "data" / "disprot" / split))
        if split == "test":
            for seq in dataset["sequence"]:
                yield encoded_sequence(seq), None
        else:
            for row in dataset:
                seq = encoded_sequence(row["sequence"])
                labels = row["disorder_labels"][: len(seq)]
                if len(labels) != len(seq):
                    raise ValueError(
                        "DisProt residue labels differ from sequence length"
                    )
                yield seq, labels


def panel(task):
    # Only sequences from test contribute to the exclusion set.
    excluded = {seq for seq, _ in read_split(task, "test")}
    train = dict(read_split(task, "train"))
    validation = dict(read_split(task, "validation"))
    validation = [
        (s, y) for s, y in validation.items() if s not in train and s not in excluded
    ]
    train = [(s, y) for s, y in train.items() if s not in excluded]
    n_train = 4096 if task == "solubility" else 512
    train = sorted(train, key=lambda row: digest(row[0]))[:n_train]
    return [
        sorted(rows, key=lambda r: (len(r[0]), r[0])) for rows in (train, validation)
    ]


def gallery(path):
    members = {}
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["group_id", "sequence_a", "sequence_b"]
    ):
        for row in batch.to_pylist():
            group = str(row["group_id"])
            members.setdefault(group, set()).update(
                encoded_sequence(row[k]) for k in ("sequence_a", "sequence_b")
            )
    # Proteins appearing under conflicting group labels cannot be scored unambiguously.
    owners = {}
    for group, sequences in members.items():
        for seq in sequences:
            owners[seq] = group if owners.get(seq, group) == group else None
    rows, n_groups = [], 0
    for group in sorted(members, key=digest):
        seqs = sorted((s for s in members[group] if owners[s] == group), key=digest)[:8]
        if len(seqs) >= 2:
            rows.extend((s, group) for s in seqs)
            n_groups += 1
            if n_groups >= 512:
                break
    if n_groups < 2:
        raise ValueError("Need at least two eligible, held-out AFDB groups")
    return sorted(rows, key=lambda r: (len(r[0]), r[0]))


@torch.inference_mode()
def extract(model, rows, residues, batch_size):
    vectors, searches, labels, lengths = [], [], [], []
    for start in range(0, len(rows), batch_size):
        seqs, target = zip(*rows[start : start + batch_size])
        inputs = {
            k: v.to(model.device)
            for k, v in model.tokenize(seqs, max_tokens=MAX_TOKENS).items()
        }
        with torch.autocast(
            device_type=model.device.type,
            dtype=torch.bfloat16,
            enabled=model.device.type == "cuda",
        ):
            out = model.readouts(inputs)
        mask = out["residue_mask"]
        lens = mask.sum(1).tolist()
        if lens != list(map(len, seqs)):
            raise ValueError(
                f"Tokenizer changed the residue count: {lens} vs {list(map(len, seqs))}"
            )
        vectors.append(
            (out["residue_embeddings"][mask] if residues else out["feature_embedding"])
            .float()
            .cpu()
            .numpy()
        )
        if model.projection is not None and not residues:
            searches.append(out["search_embedding"].float().cpu().numpy())
        labels.extend(np.concatenate(target) if residues else target)
        lengths.extend(lens)
    arrays = {
        "features": np.concatenate(vectors),
        "labels": np.asarray(labels),
        "lengths": np.asarray(lengths),
        "sequence_sha256": np.asarray([digest(s) for s, _ in rows]),
    }
    if searches:
        arrays["search"] = np.concatenate(searches)
    return arrays


def atomic_npz(path, payload):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as tmp:
        try:
            np.savez(tmp, **payload)
            os.fchmod(tmp.fileno(), 0o640)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def cached_split(model, dest, task, split, rows, batch_size):
    stamp = digest(json.dumps(rows, separators=(",", ":")))
    path = dest / f"{task}-{split}-{stamp[:16]}.npz"
    if not path.is_file():
        values = extract(model, rows, task == "disprot", batch_size)
        atomic_npz(path, values)
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k] for k in saved.files}, stamp


def checkpoint_digest(model):
    h = hashlib.sha256()
    for p in sorted(
        p for p in model.iterdir() if p.suffix in {".json", ".safetensors", ".py"}
    ):
        h.update(p.name.encode())
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def score_probes(a, b, task, dest):
    metrics, predictions = (
        {},
        {
            "labels": b["labels"],
            "lengths": b["lengths"],
            "sequence_sha256": b["sequence_sha256"],
        },
    )
    for key in ["features", "search"]:
        if key not in a:
            continue
        clf = make_probe_model("linear", "binary")
        clf.set_params(logisticregression__max_iter=1000).fit(a[key], a["labels"])
        if task == "solubility":
            pred = clf.predict_proba(b[key])[:, 1]
            val = roc_auc_score(b["labels"], pred)
        else:
            pred = clf.predict(b[key])
            val = matthews_corrcoef(b["labels"], pred)
        metrics[key] = float(val)
        predictions[key] = pred
    atomic_npz(dest / f"{task}-predictions.npz", predictions)
    return metrics


def rank_gallery(data, dest):
    scores, paired = (
        {},
        {"sequence_sha256": data["sequence_sha256"], "labels": data["labels"]},
    )
    for key in ["features", "search"]:
        if key not in data:
            continue
        x = data[key]
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        rank = np.argsort(-sim, axis=1, kind="stable")[:, :-1]
        values = per_query_metrics(rank, data["labels"])
        scores[key] = {
            "map": float(values["ap"].mean()),
            "r1": float(values["hit1"].mean()),
        }
        paired[key + "_ap"] = values["ap"]
        paired[key + "_r1"] = values["hit1"]
    atomic_npz(dest / "afdb-predictions.npz", paired)
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--afdb", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument(
        "--legacy-protsent",
        action="store_true",
        help="Load the archived local ProtSent-300M checkpoint and its bundled encoder code.",
    )
    args = ap.parse_args()
    dest = args.output_dir / args.name
    dest.mkdir(parents=True, exist_ok=True)
    fingerprint = checkpoint_digest(args.model)
    used = dest / "checkpoint.sha256"
    if used.exists() and used.read_text().strip() != fingerprint:
        raise ValueError(
            f"Output directory already holds results for another checkpoint: {dest}"
        )
    used.write_text(fingerprint + "\n")
    model = (
        LegacyReference(args.model, args.device)
        if args.legacy_protsent
        else ProteinFoundation.from_checkpoint(args.model, device=args.device).eval()
    )
    report = {
        "model": str(args.model),
        "checkpoint_sha256": fingerprint,
        "max_input_tokens": MAX_TOKENS,
        "projection": model.projection is not None,
        "tasks": {},
    }
    for task in ("solubility", "disprot"):
        train, valid = panel(task)
        a, train_hash = cached_split(model, dest, task, "train", train, args.batch_size)
        b, val_hash = cached_split(
            model, dest, task, "validation", valid, args.batch_size
        )
        scores = score_probes(a, b, task, dest)
        report["tasks"][task] = {
            "train_proteins": len(train),
            "validation_proteins": len(valid),
            "validation_class_counts": np.bincount(b["labels"]).tolist(),
            "metric": "auc" if task == "solubility" else "mcc",
            "scores": scores,
            "train_digest": train_hash,
            "validation_digest": val_hash,
        }
        print(task, report["tasks"][task], flush=True)
    if args.afdb:
        rows = gallery(args.afdb)
        data, stamp = cached_split(model, dest, "afdb", "dev", rows, args.batch_size)
        report["tasks"]["afdb"] = {
            "proteins": len(rows),
            "groups": len(set(data["labels"])),
            "scores": rank_gallery(data, dest),
            "validation_digest": stamp,
        }
    elif (dest / "metrics.json").exists():
        prior = json.loads((dest / "metrics.json").read_text())["tasks"].get("afdb")
        if prior:
            report["tasks"]["afdb"] = prior
    tmp = dest / "metrics.json.tmp"
    tmp.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, dest / "metrics.json")
    print(json.dumps(report["tasks"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
