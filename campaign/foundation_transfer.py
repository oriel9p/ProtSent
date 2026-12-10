"""Score final localization and temperature transfer from the locked foundation checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from campaign.foundation_compare import auc_placements
from campaign.foundation_dev import (
    MAX_TOKENS,
    atomic_npz,
    encoded_sequence,
    extract,
    make_probe_model,
)
from campaign.foundation_final import digest, load_models, locked_checkpoints
from campaign.prepare_foundation_data import atomic_json, pinned_panel_sources
from iclr_rebuttal.analyze import whitening_matrix

# isort: split
# foundation_dev selects the ProtBench implementation of this module.
from protein_benchmark_suite import classification_metrics

TEMPERATURE_TRAIN_PER_CLASS = 8192
WHITENING_EIGENVALUE_FLOOR = 1e-5
TASKS = ("subcellular_loc", "temperature_stability")


def read_labeled(path, sequence_col, label_col):
    if path.suffix == ".csv":
        with path.open() as handle:
            return [
                (encoded_sequence(row[sequence_col]), row[label_col])
                for row in csv.DictReader(handle)
            ]
    data = pq.read_table(path, columns=[sequence_col, label_col]).to_pydict()
    return [
        (encoded_sequence(s), y)
        for s, y in zip(data[sequence_col], data[label_col], strict=True)
    ]


def make_panel(train, test, limit_per_class=None):
    held_out_inputs = {seq for seq, _ in test}
    train = sorted({(s, y) for s, y in train if s and s not in held_out_inputs})
    if limit_per_class:
        buckets = {}
        for s, y in train:
            buckets.setdefault(y, []).append((s, y))
        train = [
            row
            for bucket in buckets.values()
            for row in heapq.nsmallest(
                limit_per_class,
                bucket,
                key=lambda r: hashlib.sha256(r[0].encode()).digest(),
            )
        ]
    if not test or any(not s for s, _ in test) or len({y for _, y in train}) < 2:
        raise ValueError(
            "Probe panels require labeled nonempty proteins and at least two training classes"
        )
    return train, test


def panels():
    paths = pinned_panel_sources()
    loc_train = paths["subcellular_loc", "dev_pool"][0]
    loc_test = paths["subcellular_loc", "test"][0]
    temp_test = paths["temperature_stability", "test"][0]
    temp_train = temp_test.with_name("train-00000-of-00001.parquet")
    return {
        "subcellular_loc": make_panel(
            read_labeled(loc_train, "input", "loc"),
            read_labeled(loc_test, "input", "loc"),
        ),
        "temperature_stability": make_panel(
            read_labeled(temp_train, "seq", "label"),
            read_labeled(temp_test, "seq", "label"),
            TEMPERATURE_TRAIN_PER_CLASS,
        ),
    }


def embed_in_order(model, rows, batch_size):
    order = np.argsort([len(seq) for seq, _ in rows], kind="stable")
    arrays = extract(
        model, [rows[i] for i in order], residues=False, batch_size=batch_size
    )
    restore = np.argsort(order)
    return {
        key: arrays[key][restore] for key in ("features", "labels", "sequence_sha256")
    }


def predict(a, b):
    probe_type = "binary" if len(np.unique(a["labels"])) == 2 else "multiclass"
    clf = make_probe_model("linear", probe_type)
    clf.set_params(logisticregression__max_iter=1000).fit(a["features"], a["labels"])
    return {
        "labels": b["labels"],
        "sequence_sha256": b["sequence_sha256"],
        "class_order": clf.classes_,
        "prediction": clf.predict(b["features"]),
        "probabilities": clf.predict_proba(b["features"]),
    }


def auc_and_influence(labels, classes, probabilities, scored):
    """One-vs-rest AUC and its paired placement influence per test protein."""
    n = len(labels)
    values, influence = [], np.zeros(n)
    for label in scored:
        positive = labels == label
        a, b = auc_placements(
            positive.astype(np.uint8), probabilities[:, classes == label].ravel()
        )
        auc = a.mean()
        values.append(auc)
        influence[positive] += (a - auc) * n / len(a)
        influence[~positive] += (b - auc) * n / len(b)
    if not values:
        return None, None
    return float(np.mean(values)), influence / len(values)


def paired_interval(delta, influence, clusters):
    # Identical encoded proteins share a variance unit.
    sums = np.bincount(clusters, weights=influence)
    n_units = len(sums)
    if n_units < 2:
        return None
    sd = np.sqrt(n_units * np.sum(sums**2) / (n_units - 1)) / len(clusters)
    return [
        float(delta),
        float(delta - 1.95996398454 * sd),
        float(delta + 1.95996398454 * sd),
    ]


def score(predictions):
    base = predictions["selected"]
    classes, labels = base["class_order"], base["labels"]
    for arrays in predictions.values():
        for key in ("class_order", "labels", "sequence_sha256"):
            np.testing.assert_array_equal(base[key], arrays[key])

    observed = np.unique(labels)
    # For a binary panel the ProtBench score uses the trained positive column.
    # Multiclass columns without positives or negatives do not define an AUC.
    candidates = classes[-1:] if len(classes) == 2 else classes
    scored = [
        label
        for label in candidates
        if np.any(labels == label) and np.any(labels != label)
    ]
    _, clusters = np.unique(base["sequence_sha256"], return_inverse=True)
    summary, auc_influences, correct = {}, {}, {}
    for name, arrays in predictions.items():
        predicted = arrays["prediction"]
        values = {
            "Accuracy": classification_metrics("multiclass", labels, predicted)[
                "Accuracy"
            ]
        }
        values["AUC"], auc_influences[name] = auc_and_influence(
            labels, classes, arrays["probabilities"], scored
        )
        summary[name] = values
        correct[name] = (predicted == labels).astype(float)

    paired = {}
    for name in predictions:
        if name == "selected":
            continue
        diff = correct["selected"] - correct[name]
        paired[name] = {
            "Accuracy": paired_interval(diff.mean(), diff - diff.mean(), clusters)
        }
        paired[name]["AUC"] = (
            paired_interval(
                summary["selected"]["AUC"] - summary[name]["AUC"],
                auc_influences["selected"] - auc_influences[name],
                clusters,
            )
            if scored
            else None
        )
    return {
        "encoders": summary,
        "selected_minus": paired,
        "scored_auc_classes": [str(y) for y in scored],
        "train_classes_absent_from_test": np.setdiff1d(classes, observed).tolist(),
        "untrained_test_classes": np.setdiff1d(observed, classes).tolist(),
        "test_class_counts": {str(k): v for k, v in Counter(labels.tolist()).items()},
        "test_proteins": len(labels),
        "unique_test_inputs": int(clusters.max()) + 1,
    }


def selected_whitening(train, test, raw, path):
    fit = train["features"]
    mean = fit.mean(axis=0, keepdims=True)
    matrix = whitening_matrix(fit - mean, WHITENING_EIGENVALUE_FLOOR)
    whitened = predict(
        {**train, "features": (fit - mean) @ matrix},
        {**test, "features": (test["features"] - mean) @ matrix},
    )
    paired = score({"selected": whitened, "raw": raw})
    atomic_npz(
        path,
        {
            "mean": mean,
            "matrix": matrix,
            **{key: whitened[key] for key in ("prediction", "probabilities")},
        },
    )
    return {
        "raw": paired["encoders"]["raw"],
        "whitened": paired["encoders"]["selected"],
        "whitened_minus_raw": paired["selected_minus"]["raw"],
        "fit": {
            "method": "full-rank PCA whitening",
            "split": "task train",
            "proteins": len(fit),
            "ordered_sequence_hashes_sha256": digest(train["sequence_sha256"].tolist()),
            "dimensions": matrix.shape[1],
            "eigenvalue_floor": WHITENING_EIGENVALUE_FLOOR,
        },
        "predictions_and_transform": path.name,
    }


def evaluate(models, datasets, destination, batch_size):
    predictions = {task: {} for task in datasets}
    whitening = {}
    for name, model in models:
        for task, (train, test) in datasets.items():
            print(
                f"Scoring {task} with {name} on {len(test):,} test proteins", flush=True
            )
            a = embed_in_order(model, train, batch_size)
            b = embed_in_order(model, test, batch_size)
            raw = predict(a, b)
            predictions[task][name] = raw
            if name == "selected":
                whitening[task] = selected_whitening(
                    a, b, raw, destination / f"{task}_selected_whitening.npz"
                )
    summary = {}
    for task, by_model in predictions.items():
        base = by_model["selected"]
        atomic_npz(
            destination / f"{task}_predictions.npz",
            {
                **{
                    key: base[key]
                    for key in ("labels", "sequence_sha256", "class_order")
                },
                **{
                    f"{name}_{key}": arrays[key]
                    for name, arrays in by_model.items()
                    for key in ("prediction", "probabilities")
                },
            },
        )
        train, test = datasets[task]
        summary[task] = {
            **score(by_model),
            "train_proteins": len(train),
            "train_sha256": digest(train),
            "test_sha256": digest(test),
            "selected_whitening": {
                **whitening[task],
                "prediction_order": f"{task}_predictions.npz",
            },
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    destination = args.run / "transfer_eval"
    models, identity = locked_checkpoints(args.run, destination)
    results = evaluate(
        load_models(models, args.device), panels(), destination, args.batch_size
    )
    atomic_json(
        destination / "results.json",
        {
            **identity,
            "interval_format": ["estimate", "lower_95", "upper_95"],
            "max_input_tokens": MAX_TOKENS,
            "temperature_train_cap_per_class": TEMPERATURE_TRAIN_PER_CLASS,
            "probe_protocol": {
                "readout": "frozen mean of last-layer residue embeddings",
                "probe": "ProtBench StandardScaler and logistic regression",
                "solver": "lbfgs",
                "regularization_c": 1.0,
                "max_iterations": 1000,
                "training": "official train, deduplicated by sequence and label, with final-equivalent encoded sequences excluded",
                "temperature_sampling": "lowest SHA-256 encoded-sequence hashes within each training class",
                "evaluation": "complete pinned official test, in source order",
                "auc": "binary positive class or macro one-vs-rest over trained classes with positive and negative test support",
                "paired_intervals": "normal intervals from AUC placements and accuracy differences, clustering identical encoded proteins",
            },
            "tasks": results,
        },
    )
    print(destination / "results.json", flush=True)


if __name__ == "__main__":
    main()
