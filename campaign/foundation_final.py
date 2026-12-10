"""Evaluate the locked foundation checkpoint on the final SCOPe and feature panels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from campaign.foundation_dev import (
    MAX_TOKENS,
    ROOT,
    LegacyReference,
    atomic_npz,
    checkpoint_digest,
    encoded_sequence,
    extract,
    make_probe_model,
    panel,
)
from campaign.foundation_stage import REVISION
from campaign.prepare_foundation_data import HF_HUB, atomic_json, pinned_panel_sources
from campaign.train_foundation import ProteinFoundation, mean_residues

# isort: split
# foundation_dev selects the ProtBench implementation of these modules.
from token_classification_probe import fit_residue_linear_probe

from protein_benchmark_suite import _decode_residue_label

BENCH = ROOT / "results/benchmarks/standalone_mmseqs"
sys.path.insert(0, str(BENCH))

from rerank_300m import CHECKPOINT, ResidueIndex, score_candidates
from residue_whitening import save_transform, whiten_residues
from whitening_300m import (
    average_precision_sum,
    collect,
    gallery,
    rank_cos,
    residue_transform,
)

from bootstrap_ci import boot_ci
from iclr_rebuttal.embed_all import PFAM_N, PFAM_SEED
from iclr_rebuttal.replay_inputs import DATA, SPLIT_DIGESTS, pfam_exclusions

SCOPE_TOKENS = 1024
DEPTH = 30
FEATURE_BOOTSTRAPS = 2000
BASE = HF_HUB / "models--biohub--ESMC-300M/snapshots" / REVISION
SCOPE_IDS_SHA256 = "e4c8a725c115c9fab1d689ccc3df4294ec973a8b9529442771abae57af5fcf49"
SCOPE_FAMILY_SHA256 = "5bd8ee4ff79b92bdf569ac7ca0a8c01d23a4d97d8bdb5259ea47f68e223a53c9"
SCORE_NAMES = {"hit1": "r1", "ap": "map"}
RETRIEVAL_READOUTS = ("residue_mean", "archived_mean")
ENCODERS = {
    "vanilla": BASE,
    "previous_protsent": Path(os.environ.get("PROTSENT_ARCHIVED_300M", CHECKPOINT)),
}


def digest(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def scope_and_pfam():
    sources = pinned_panel_sources()
    scope_path, _ = sources["scope40", "test_gallery"]
    scope = pq.read_table(scope_path, columns=["id", "sequence", "family"]).to_pydict()
    for key, expected in (
        ("id", SCOPE_IDS_SHA256),
        ("sequence", SPLIT_DIGESTS["scope"]),
        ("family", SCOPE_FAMILY_SHA256),
    ):
        if digest(scope[key]) != expected:
            raise ValueError(f"SCOPe-40 ordered {key} differs from the archived panel")

    draw = (
        pl.read_parquet(DATA / "pfam_sorted.parquet", columns=["sequence"])
        .sample(n=PFAM_N, seed=PFAM_SEED)["sequence"]
        .to_list()
    )
    if digest(draw) != SPLIT_DIGESTS["pfam_fit"]:
        raise ValueError(
            "Cannot apply archived Pfam exclusion indices to a different draw"
        )
    exclusions = set(pfam_exclusions())
    fit = [seq for i, seq in enumerate(draw) if i not in exclusions][:3000]
    if len(fit) != 3000:
        raise ValueError(
            "The archived whitening fit requires 3,000 filtered Pfam domains"
        )
    return scope, fit


def feature_panels():
    sources = pinned_panel_sources()
    sol_train, _ = panel("solubility")
    path, _ = sources["solubility", "test"]
    with path.open() as handle:
        sol_test = [
            (encoded_sequence(r["sequences"]), int(r["labels"]))
            for r in csv.DictReader(handle)
        ]

    def ss3(path):
        data = pq.read_table(path, columns=["input", "label"])
        for row in data.to_pylist():
            if len(row["input"]) != len(row["label"]):
                raise ValueError("SS3 residue labels differ from sequence length")
            seq = encoded_sequence(row["input"])
            yield seq, _decode_residue_label("ss3", "label", row["label"])[: len(seq)]

    path, _ = sources["ss3", "test"]
    ss3_test = list(ss3(path))
    held_out = {seq for seq, _ in ss3_test}
    ss3_train = sorted(
        (
            (seq, y)
            for seq, y in ss3(path.with_name("train-00000-of-00001.parquet"))
            if seq not in held_out
        ),
        key=lambda row: (len(row[0]), row[0]),
    )
    return {"solubility": (sol_train, sol_test), "ss3": (ss3_train, ss3_test)}


@torch.inference_mode()
def retrieval_embeddings(model, sequences, batch_size, *, pooled):
    """Restore archive order after length-bucketed inference."""
    lengths = np.asarray([min(len(s), SCOPE_TOKENS - 2) for s in sequences])
    if (lengths == 0).any():
        raise ValueError("Cannot encode an empty retrieval sequence")
    offsets = np.cumsum([0, *lengths])
    index = dense = None
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(sequences), batch_size):
        ids = order[start : start + batch_size]
        seqs = [sequences[i][: int(lengths[i])] for i in ids]
        tokens = {
            k: v.to(model.device)
            for k, v in model.tokenize(seqs, max_tokens=SCOPE_TOKENS).items()
        }
        out = model.readouts(tokens)
        hidden = out["residue_embeddings"]
        if index is None:
            width = hidden.size(-1)
            index = ResidueIndex(
                hidden.new_empty((int(offsets[-1]), width), dtype=torch.float32),
                offsets,
            )
            if pooled:
                dense = {
                    key: np.empty((len(sequences), width), np.float32)
                    for key in RETRIEVAL_READOUTS
                }
                if model.projection is not None:
                    dense["search_projection"] = np.empty_like(dense["residue_mean"])
        # Historical pooling includes the two boundary tokens. Historical MaxSim excludes them.
        columns = torch.arange(hidden.size(1), device=model.device)
        nres = torch.tensor(lengths[ids], device=model.device)
        attention = tokens["attention_mask"].bool()
        if not torch.equal(attention, columns < nres[:, None] + 2):
            raise ValueError(
                "Retrieval tokenizer must emit one token per residue and two boundary tokens"
            )
        for j, i in enumerate(ids):
            F.normalize(
                hidden[j, 1 : 1 + lengths[i]].float(),
                dim=1,
                out=index.values[offsets[i] : offsets[i + 1]],
            )
        if pooled:
            dense["residue_mean"][ids] = out["feature_embedding"].cpu().numpy()
            dense["archived_mean"][ids] = mean_residues(hidden, attention).cpu().numpy()
            if "search_projection" in dense:
                dense["search_projection"][ids] = out["search_embedding"].cpu().numpy()
    return index, dense


def rank_scope(family, dense, index, white):
    sf = np.asarray([".".join(f.split(".")[:3]) for f in family])
    predictions = {}
    for pooling, vectors in dense.items():
        ranks = rank_cos(vectors)
        for task in ("family", "other_family"):
            ranking, relevance = gallery(ranks, family, sf, task)
            eligible = relevance.any(axis=1)
            denominator = np.maximum(1, relevance.sum(axis=1))
            apo = average_precision_sum(relevance) / denominator
            root = f"{pooling}|{task}"
            shortlist = ranking[:, :DEPTH]
            near = relevance[:, :DEPTH]
            predictions[f"{root}|eligible"] = eligible
            predictions[f"{root}|shortlist"] = shortlist
            predictions[f"{root}|coverage_at_30"] = near.any(axis=1)
            collect(predictions, f"{root}|pooled", relevance[:, 0], apo, eligible)
            for name, cache in (("raw", index), ("white_fp16", white)):
                score = score_candidates(shortlist, cache)
                order = np.argsort(-score, axis=1, kind="stable")
                reranked = np.take_along_axis(near, order, axis=1)
                adjusted = (
                    apo
                    + (average_precision_sum(reranked) - average_precision_sum(near))
                    / denominator
                )
                collect(
                    predictions, f"{root}|{name}", reranked[:, 0], adjusted, eligible
                )
                predictions[f"{root}|{name}|reranked"] = np.take_along_axis(
                    shortlist, order, axis=1
                )
    return predictions


def scope_means(arrays, prefix, eligible):
    return {
        metric: float(arrays[f"{prefix}|{key}"][eligible].mean())
        for key, metric in SCORE_NAMES.items()
    }


def paired_scope(eligible, left, left_prefix, right, right_prefix):
    result = {}
    for key, metric in SCORE_NAMES.items():
        a = np.asarray(left[f"{left_prefix}|{key}"], dtype=np.float64)
        b = np.asarray(right[f"{right_prefix}|{key}"], dtype=np.float64)
        if a.shape != eligible.shape or b.shape != eligible.shape:
            raise ValueError("Saved scope predictions have the wrong query count")
        result[metric] = boot_ci((a - b)[eligible])
    return result


def compare_scope(predictions, archives):
    """Paired comparisons within the same locked ordered query panel."""
    selected = predictions["selected"]
    report = {}
    readouts = list(RETRIEVAL_READOUTS)
    if "search_projection|family|eligible" in selected:
        readouts.append("search_projection")
    for pooling in readouts:
        for task in ("family", "other_family"):
            root = f"{pooling}|{task}"
            eligible = selected[f"{root}|eligible"]
            row = {
                "eligible_queries": int(eligible.sum()),
                "encoders": {},
                "paired": {},
            }
            for name, arrays in predictions.items():
                # Encoders without a learned projection use their residue mean for search.
                source = (
                    root
                    if pooling != "search_projection" or f"{root}|eligible" in arrays
                    else f"residue_mean|{task}"
                )
                np.testing.assert_array_equal(eligible, arrays[f"{source}|eligible"])
                values = {
                    mode: scope_means(arrays, f"{source}|{mode}", eligible)
                    for mode in ("pooled", "raw", "white_fp16")
                }
                values["coverage_at_30"] = float(
                    arrays[f"{source}|coverage_at_30"][eligible].mean()
                )
                row["encoders"][name] = values
                row["paired"][name + "_whitened_minus_raw"] = paired_scope(
                    eligible, arrays, f"{source}|white_fp16", arrays, f"{source}|raw"
                )
                if name != "selected":
                    for mode in ("pooled", "raw", "white_fp16"):
                        row["paired"][f"selected_minus_{name}_{mode}"] = paired_scope(
                            eligible,
                            selected,
                            f"{root}|{mode}",
                            arrays,
                            f"{source}|{mode}",
                        )
            if pooling == "search_projection":
                for mode in ("pooled", "raw", "white_fp16"):
                    row["paired"][f"projection_minus_residue_mean_{mode}"] = (
                        paired_scope(
                            eligible,
                            selected,
                            f"{root}|{mode}",
                            selected,
                            f"residue_mean|{task}|{mode}",
                        )
                    )
            if archives is not None:
                historical, mmseqs = archives
                np.testing.assert_array_equal(eligible, historical[f"{task}|eligible"])
                if task == "family":
                    row["indexed_gpu_mmseqs"] = scope_means(mmseqs, "gpu", eligible)
                    row["paired"]["selected_whitened_minus_indexed_gpu_mmseqs"] = (
                        paired_scope(
                            eligible, selected, f"{root}|white_fp16", mmseqs, "gpu"
                        )
                    )
                if pooling == "archived_mean":
                    row["archived_checkpoints"] = {}
                    for archive in ("esmc_300m", "protsent_esmc_300m"):
                        values = {}
                        for mode in ("pooled", "raw", "white_fp16"):
                            reference = f"{task}|{archive}|own|{mode}"
                            values[mode] = scope_means(historical, reference, eligible)
                            row["paired"][
                                f"selected_minus_archived_{archive}_{mode}"
                            ] = paired_scope(
                                eligible,
                                selected,
                                f"{root}|{mode}",
                                historical,
                                reference,
                            )
                        row["archived_checkpoints"][archive] = values
            report[root] = row
    return report


def feature_probe(model, rows, task, batch_size):
    train, test = rows
    token_labels = task == "ss3"
    a = extract(model, train, token_labels, batch_size)
    b = extract(model, test, token_labels, batch_size)
    data = {key: b[key] for key in ("labels", "lengths", "sequence_sha256")}
    if token_labels:
        train_valid = a["labels"] >= 0
        clf = fit_residue_linear_probe(
            a["features"][train_valid], a["labels"][train_valid]
        )
        p = clf.predict(b["features"])
    else:
        clf = make_probe_model("linear", "binary")
        clf.set_params(logisticregression__max_iter=1000).fit(
            a["features"], a["labels"]
        )
        p = clf.predict_proba(b["features"])[:, 1]
    return {**data, "prediction": p}


def intervals(point, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return tuple(map(float, (point, lo, hi)))


def ss3_statistics(counts):
    diag = np.diagonal(counts, axis1=-2, axis2=-1)
    accuracy = diag.sum(axis=-1) / counts.sum(axis=(-2, -1))
    den = counts.sum(axis=-1) + counts.sum(axis=-2)
    f1 = np.divide(2 * diag, den, out=np.zeros_like(diag, dtype=float), where=den > 0)
    return np.column_stack((accuracy, f1.mean(axis=-1)))


def compare_features(predictions, task):
    ref = predictions["selected"]
    for arrays in predictions.values():
        for key in ("sequence_sha256", "labels", "lengths"):
            np.testing.assert_array_equal(ref[key], arrays[key])
    y = ref["labels"]
    n = len(ref["lengths"])
    resampled = np.random.default_rng(19).integers(n, size=(FEATURE_BOOTSTRAPS, n))
    points, draws = {}, {}
    for name, arrays in predictions.items():
        p = arrays["prediction"]
        if task == "ss3":
            metrics = ("accuracy", "macro_f1")
            valid = y >= 0
            groups = np.repeat(np.arange(n), arrays["lengths"])[valid]
            cells = (groups * 3 + y[valid]) * 3 + p[valid]
            confusion = np.bincount(cells, minlength=n * 9).reshape(n, 3, 3)
            points[name] = ss3_statistics(confusion[None].sum(axis=1, dtype=np.int64))[
                0
            ]
            draws[name] = ss3_statistics(
                confusion[resampled].sum(axis=1, dtype=np.int64)
            )
        else:
            metrics = ("auroc",)
            points[name] = np.array([roc_auc_score(y, p)])
            draws[name] = np.array(
                [
                    [roc_auc_score(y[ids], p[ids])]
                    for ids in resampled
                    if np.unique(y[ids]).size == 2
                ]
            )
    return {
        "test_proteins": n,
        "encoders": {
            name: {
                metric: intervals(points[name][i], draws[name][:, i])
                for i, metric in enumerate(metrics)
            }
            for name in points
        },
        "selected_minus": {
            name: {
                metric: intervals(
                    points["selected"][i] - points[name][i],
                    draws["selected"][:, i] - draws[name][:, i],
                )
                for i, metric in enumerate(metrics)
            }
            for name in points
            if name != "selected"
        },
    }


def evaluate(models, scope, fit, panels, destination, batch_size, archives=None):
    dataset_sha256 = digest(scope)
    pfam_sha256 = digest(fit)
    predictions = {}
    feature_predictions = {task: {} for task in panels}
    for name, model in models:
        print(f"Scoring {name}", flush=True)
        index, dense = retrieval_embeddings(
            model, scope["sequence"], batch_size, pooled=True
        )
        fit_index, _ = retrieval_embeddings(model, fit, batch_size, pooled=False)
        mean, projection = residue_transform(fit_index.rows())
        del fit_index
        white = ResidueIndex(
            whiten_residues(index.values, mean, projection).half(), index.offsets
        )
        if name == "selected":
            save_transform(
                destination / "residue_whitening.npz",
                mean,
                projection,
                checkpoint=str(model.mlm.name_or_path),
                fit_digest=pfam_sha256,
            )
        predictions[name] = rank_scope(np.array(scope["family"]), dense, index, white)
        del index, white, mean, projection
        for task, rows in panels.items():
            feature_predictions[task][name] = feature_probe(
                model, rows, task, batch_size
            )

    atomic_npz(
        destination / "scope_per_query.npz",
        {
            "query_ids": np.asarray(scope["id"]),
            "query_families": np.asarray(scope["family"]),
            **{
                f"{name}|{k}": v
                for name, arrays in predictions.items()
                for k, v in arrays.items()
            },
        },
    )
    for task, pred in feature_predictions.items():
        atomic_npz(
            destination / f"{task}_predictions.npz",
            {
                **{
                    k: pred["selected"][k]
                    for k in ("labels", "lengths", "sequence_sha256")
                },
                **{name: values["prediction"] for name, values in pred.items()},
            },
        )
    return {
        "interval_format": ["estimate", "lower_95", "upper_95"],
        "scope_panel_sha256": dataset_sha256,
        "scope_sequence_sha256": digest(scope["sequence"]),
        "scope_shortlist_depth": DEPTH,
        "scope_max_tokens": SCOPE_TOKENS,
        "scope": compare_scope(predictions, archives),
        "whitening_pfam_domains": len(fit),
        "whitening_pfam_sha256": pfam_sha256,
        "feature_max_tokens": MAX_TOKENS,
        "feature_probe_train_sha256": {
            task: digest(train) for task, (train, _) in panels.items()
        },
        "feature_probe_test_sha256": {
            task: digest(test) for task, (_, test) in panels.items()
        },
        "feature_probe_train_proteins": {
            task: len(train) for task, (train, _) in panels.items()
        },
        "features": {
            task: compare_features(pred, task)
            for task, pred in feature_predictions.items()
        },
    }


def locked_checkpoints(run, destination):
    pointer = (run / "selected.json").read_bytes()
    selected = json.loads(pointer)
    checkpoint = Path(selected.get("checkpoint_relative", selected["checkpoint"]))
    checkpoint = (run / checkpoint).resolve()
    if not (checkpoint / "readouts.json").is_file():
        raise ValueError(
            f"Selected checkpoint is missing foundation export metadata: {checkpoint}"
        )
    models = {"selected": checkpoint, **ENCODERS}
    identity = {
        "selection_sha256": hashlib.sha256(pointer).hexdigest(),
        "encoders": {
            name: {"path": str(path), "sha256": checkpoint_digest(path)}
            for name, path in models.items()
        },
    }
    expected = selected.get("checkpoint_sha256")
    if expected and identity["encoders"]["selected"]["sha256"] != expected:
        raise ValueError(
            "Final checkpoint weights or configuration differ from the development selection"
        )
    destination.mkdir(exist_ok=True)
    used = destination / "selection.json"
    if used.exists() and json.loads(used.read_text()) != identity:
        raise ValueError(
            f"Final evaluation was already locked to a different selection in {destination}"
        )
    atomic_json(used, identity)
    return models, identity


def load_models(models, device):
    for name, path in models.items():
        yield (
            name,
            (
                LegacyReference(path, device)
                if name == "previous_protsent"
                else ProteinFoundation.from_checkpoint(path, device=device).eval()
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    destination = args.run / "final_eval"
    models, identity = locked_checkpoints(args.run, destination)
    scope, fit = scope_and_pfam()
    panels = feature_panels()

    archive_files = [
        BENCH / name
        for name in (
            "matched_300m_per_query.npz",
            "indexed_mmseqs_per_query.npz",
        )
    ]
    archive_sha256 = {}
    for path in archive_files:
        with path.open("rb") as handle:
            archive_sha256[path.name] = hashlib.file_digest(
                handle, "sha256"
            ).hexdigest()
    with (
        np.load(archive_files[0], allow_pickle=False) as historical,
        np.load(archive_files[1], allow_pickle=False) as mmseqs,
    ):
        result = evaluate(
            load_models(models, args.device),
            scope,
            fit,
            panels,
            destination,
            args.batch_size,
            (historical, mmseqs),
        )
    atomic_json(
        destination / "results.json",
        {**identity, "archive_sha256": archive_sha256, **result},
    )
    print(destination / "results.json", flush=True)


if __name__ == "__main__":
    main()
