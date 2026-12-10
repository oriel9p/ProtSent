"""Evaluate the archived 300M SCOPe scorer on ProtBench's sequence-level test splits.

Run from the ProtSent root. The published 23-task suite uses the local copy of
ProtBench for split preparation. Both pooled controls and reranking use the
same sequence encodings, gallery order, uniform 3-NN vote and test queries.
"""

import argparse
import hashlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rerank_300m import (
    CHECKPOINT,
    ResidueIndex,
    encode_residues,
    load_encoder,
    score_candidates,
)
from residue_whitening import load_transform, whiten_residues
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from benchmark_tasks import TASKS
from protein_benchmark_suite import prepare_data


def split_digest(sequences, labels):
    digest = hashlib.sha256()
    for seq, label in zip(sequences, labels, strict=True):
        digest.update(json.dumps([seq, label], separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def encode(sequences, transform, work):
    """Encode each unique input once. Spill larger residue galleries to temporary storage."""
    unique = sorted({seq[:1022] for seq in sequences}, key=lambda s: (len(s), s))
    if not unique or not unique[0]:
        raise ValueError("Cannot score an empty sequence")
    ids = {seq: i for i, seq in enumerate(unique)}
    indices = np.fromiter((ids[s[:1022]] for s in sequences), dtype=np.int64)
    offsets = np.cumsum([0, *map(len, unique)])
    model = load_encoder()
    shape = (int(offsets[-1]), 960)
    if 2 * shape[0] * shape[1] < torch.cuda.mem_get_info()[0] * 0.6:
        tokens = torch.empty(shape, device="cuda", dtype=torch.float16)
    else:
        backing = np.memmap(
            work / "residues.fp16", mode="w+", dtype=np.float16, shape=shape
        )
        tokens = torch.from_numpy(backing)
    pooled = np.empty((len(unique), shape[1]), dtype=np.float32)
    for start in range(0, len(unique), 96):
        stop = min(start + 96, len(unique))
        raw, _ = encode_residues(
            unique[start:stop],
            None,
            model,
            as_index=True,
            pooled_out=pooled[start:stop],
        )
        tokens[offsets[start] : offsets[stop]].copy_(
            whiten_residues(raw.values, *transform).half()
        )
        del raw
    if not np.isfinite(pooled).all():
        raise ValueError("Non-finite pooled embeddings")
    return torch.from_numpy(pooled).cuda(), ResidueIndex(tokens, offsets), indices


def rank_pooled(pooled, train, test):
    gallery = pooled[train]
    unit = F.normalize(gallery)
    knn, candidates = [], []
    for start in range(0, len(test), 128):
        queries = pooled[test[start : start + 128]]
        # Stable sorting uses the original gallery row for exact score ties.
        euc = torch.cdist(queries, gallery)
        knn.append(euc.argsort(stable=True)[:, :3].cpu().numpy())
        cos = F.normalize(queries) @ unit.T
        candidates.append(
            cos.argsort(descending=True, stable=True)[:, :30].cpu().numpy()
        )
    return np.concatenate(knn), np.concatenate(candidates)


def rank_residues(index, candidates, train, test):
    """Score only shortlisted rows. A host-backed index stages small query groups."""
    rows = index.rows()
    result = []
    batch = 256 if index.values.is_cuda else 8
    for start in range(0, len(test), batch):
        orig = candidates[start : start + batch]
        ids = train[orig]
        qids = test[start : start + batch]
        if index.values.is_cuda:
            scores = score_candidates(ids, index, queries=[rows[i] for i in qids])
        else:
            unique, inverse = np.unique(ids, return_inverse=True)
            lengths = np.diff(index.offsets)[unique]
            gpu = ResidueIndex(
                torch.cat([rows[i] for i in unique]).cuda(), np.cumsum([0, *lengths])
            )
            scores = score_candidates(
                inverse.reshape(ids.shape), gpu, queries=[rows[i].cuda() for i in qids]
            )
            del gpu
        rank = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        result.append(np.take_along_axis(orig, rank, axis=1))
    return np.concatenate(result)


def predict_and_score(kind, train, truth, neighbours):
    labels = train[neighbours]
    if kind == "regression":
        pred = labels.mean(axis=1)
        corr = spearmanr(truth, pred).statistic
        return pred, {
            "MSE": float(np.square(truth - pred).mean()),
            "Spearman": float(corr) if np.isfinite(corr) else 0.0,
        }

    classes = np.unique(train)
    counts = np.zeros((len(labels), len(classes)), dtype=np.uint8)
    np.add.at(
        counts, (np.arange(len(labels))[:, None], np.searchsorted(classes, labels)), 1
    )
    pred = classes[counts.argmax(axis=1)]
    metrics = {"Accuracy": float(np.mean(truth == pred))}
    if kind == "binary":
        positive = np.union1d(train, truth)[-1]
        metrics["F1"] = float(
            f1_score(truth, pred, pos_label=positive, zero_division=0)
        )
        if len(classes) == 2 and np.array_equal(np.unique(truth), classes):
            fraction = counts[:, 1] / neighbours.shape[1]
            metrics["AUC"] = float(roc_auc_score(truth == positive, fraction))
            metrics["AP"] = float(average_precision_score(truth == positive, fraction))
    else:
        for key, avg in (("F1_Macro", "macro"), ("F1_Weighted", "weighted")):
            metrics[key] = float(f1_score(truth, pred, average=avg, zero_division=0))
        if len(classes) > 2 and np.array_equal(classes, np.unique(truth)):
            metrics["AUC"] = float(
                roc_auc_score(truth, counts / neighbours.shape[1], multi_class="ovr")
            )
    return pred, metrics


@torch.inference_mode()
def evaluate(args):
    cfg = TASKS[args.task]
    if (
        cfg.eval_mode != "standard"
        or cfg.problem_type not in ("binary", "multiclass", "regression")
        or set(cfg.input_map) != {"seq"}
    ):
        raise ValueError(
            f"{args.task} does not use a standard single-sequence kNN probe"
        )
    tr, tr_y, te, te_y, _, meta = prepare_data(
        cfg, max_samples=100_000, eval_split="test"
    )
    if meta["cv_fallback"] or meta["resolved_eval_split"] != "test" or not tr or not te:
        raise ValueError(f"No test split for {args.task}")
    if args.smoke:
        tr, tr_y, te, te_y = tr[:40], tr_y[:40], te[:5], te_y[:5]
    reference = json.loads(Path(__file__).with_name("whitening.json").read_text())
    with np.load(args.transform, allow_pickle=False) as saved:
        digest = str(saved["fit_sha256"])
        if digest != reference["residue_fit_sha256"] or saved["projection"].shape != (
            960,
            960,
        ):
            raise ValueError("Expected the archived full-width Pfam residue transform")
    transform = load_transform(args.transform, checkpoint=CHECKPOINT, device="cuda")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="protsent-transfer-") as temp:
        pooled, tokens, ids = encode([*tr, *te], transform, Path(temp))
        train, test = ids[: len(tr)], ids[len(tr) :]
        baseline, candidates = rank_pooled(pooled, train, test)
        reranked = rank_residues(tokens, candidates, train, test)
        n_unique = len(pooled)
        del tokens
    train_y, truth = np.asarray(tr_y), np.asarray(te_y)
    arrays = {"truth": truth, "train_y": train_y}
    metrics = {}
    for name, ranking in (
        ("pooled_euclidean", baseline),
        ("pooled_cosine", candidates[:, :3]),
        ("white_fp16_maxsim", reranked),
    ):
        pred, metrics[name] = predict_and_score(
            cfg.problem_type, train_y, truth, ranking
        )
        arrays[f"{name}_pred"] = pred
        arrays[f"{name}_neighbours"] = ranking

    out = args.out_dir / "smoke" if args.smoke else args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    # Match the two accuracy rows in the paper even if the suite later provides AUC.
    primary = (
        "Accuracy"
        if args.task in {"remote_homology", "temperature_stability"}
        else cfg.main_metric
    )
    if args.smoke and primary not in metrics["pooled_cosine"]:
        primary = "Accuracy"
    primary_scores = {name: scores[primary] for name, scores in metrics.items()}
    report = {
        "task": args.task,
        "task_name": cfg.name,
        "problem_type": cfg.problem_type,
        "main_metric": primary,
        "protocol": meta,
        "smoke": args.smoke,
        "checkpoint": CHECKPOINT,
        "residue_fit_sha256": digest,
        "shortlist_k": candidates.shape[1],
        "knn_k": baseline.shape[1],
        "residue_cap": 1022,
        "encoder_dtype": "float32",
        "n_train": len(tr),
        "n_test": len(te),
        "n_unique_inputs": n_unique,
        "train_sha256": split_digest(tr, train_y.tolist()),
        "test_sha256": split_digest(te, truth.tolist()),
        "metrics": metrics,
        "runtime_seconds": time.monotonic() - start,
    }
    with tempfile.TemporaryDirectory(dir=out) as temp:
        npz = Path(temp) / f"{args.task}.npz"
        summary = npz.with_suffix(".json")
        np.savez_compressed(npz, **arrays)
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.replace(npz, out / npz.name)
        os.replace(summary, out / summary.name)
    print(json.dumps(primary_scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        choices=(
            "remote_homology",
            "metal_ion_binding",
            "subcellular_loc",
            "binary_subcellular_localization",
            "material_production",
            "profet_np_sp_cleaved",
            "signalp_binary",
            "solubility",
            "temperature_stability",
            "fluorescence",
            "stability",
            "thermostability",
            "optimal_ph",
            "enzyme_catalytic_efficiency",
            "cloning_clf",
            "variant_effect",
        ),
    )
    parser.add_argument("--transform", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small split through both output files",
    )
    logging.basicConfig(level=logging.INFO)
    evaluate(parser.parse_args())
