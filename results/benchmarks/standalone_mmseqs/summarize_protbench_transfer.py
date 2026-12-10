"""Summarize completed 300M ProtBench test tasks and paired query bootstrap intervals."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "ism" / "protsent_esmc_300m_v2_knn"
ARMS = ("pooled_euclidean", "pooled_cosine", "white_fp16_maxsim")


def observations(data, report):
    """Recover each query's predictions or class vote counts from its saved neighbours."""
    train, truth = data["train_y"], data["truth"]
    n, k = report["n_test"], report["knn_k"]
    if truth.shape != (n,) or train.shape != (report["n_train"],) or k != 3:
        raise ValueError("Unexpected label or neighbour dimensions")
    metric = report["main_metric"]
    classes = np.unique(train)
    values = []
    for name in ARMS:
        neighbours = data[f"{name}_neighbours"]
        if (
            neighbours.shape != (n, k)
            or neighbours.min() < 0
            or neighbours.max() >= len(train)
        ):
            raise ValueError(f"Invalid neighbour IDs for {name}")
        labels = train[neighbours]
        pred = data[f"{name}_pred"]
        if report["problem_type"] == "regression":
            np.testing.assert_allclose(pred, labels.mean(axis=1))
        else:
            # Three uniform votes: the mode, or the smallest class in a three-way tie.
            ordered = np.sort(labels, axis=1)
            np.testing.assert_array_equal(
                pred,
                np.where(ordered[:, 1] == ordered[:, 2], ordered[:, 2], ordered[:, 0]),
            )
        if metric == "Spearman":
            if not np.isfinite(pred).all() or not np.isfinite(truth).all():
                raise ValueError("Non-finite regression observations")
            values.append(np.unique(pred, return_inverse=True)[1][:, None])
        elif metric == "Accuracy":
            values.append((truth == pred)[:, None].astype(int))
        elif metric == "AUC":
            np.testing.assert_array_equal(classes, np.unique(truth))
            # Macro one-vs-rest includes every class. Binary AUC uses the positive class.
            relevant = classes[-1:] if len(classes) == 2 else classes
            values.append(
                np.column_stack([(labels == c).sum(axis=1) for c in relevant])
            )
        else:
            raise ValueError(f"Unsupported primary metric {metric!r}")
    return np.unique(truth, return_inverse=True)[1], values


def score(metric, truth, values, weights):
    if metric == "Accuracy":
        return np.average(values[:, 0], weights=weights)
    if metric == "Spearman":
        # Midranks change after resampling, including the multiplicity of tied labels.
        centered = []
        for index in (truth, values[:, 0]):
            mass = np.bincount(index, weights=weights)
            centered.append((mass.cumsum() - (mass + weights.sum()) / 2)[index])
        x, y = centered
        denom = np.sqrt(np.sum(weights * x * x) * np.sum(weights * y * y))
        return np.sum(weights * x * y) / denom if denom else 0.0
    auc = []
    for col in range(values.shape[1]):
        positive = truth == (1 if values.shape[1] == 1 else col)
        # Three votes give exactly four score bins. Count positive-negative wins plus half ties.
        negative, pos = np.bincount(
            4 * positive + values[:, col], weights=weights, minlength=8
        ).reshape(2, 4)
        pairs = pos.sum() * negative.sum()
        if pairs == 0:
            return np.nan
        auc.append(np.sum(pos * (negative.cumsum() - negative / 2)) / pairs)
    return np.mean(auc)


def mmseqs_score(row, report, truth):
    """Include the archived test score only when the evaluation sets and metric match."""
    if row is None or row["eval_split"] != "test":
        return None
    if any(row[key] != report[key] for key in ("problem_type", "n_train", "n_test")):
        return None
    # The uncapped alignment loader shuffles once before its random split.
    # The suite's 100k cap adds a second shuffle even when the sizes agree.
    if report["protocol"]["eval_strategy"] == "test_random_split":
        return None
    metric = report["main_metric"]
    if metric == "AUC" and row.get("AUC_n_classes") != len(np.unique(truth)):
        return None
    return row.get(metric)


def summarize(path, historical, mmseqs, n_boot, seed):
    report = json.loads(path.read_text())
    if report["smoke"] or report["protocol"]["resolved_eval_split"] != "test":
        raise ValueError(f"Expected a full test split in {path}")
    metric = report["main_metric"]
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        truth, arms = observations(data, report)
    ones = np.ones(len(truth), dtype=np.int64)
    points = [score(metric, truth, a, ones) for a in arms]
    for name, value in zip(ARMS, points, strict=True):
        np.testing.assert_allclose(
            value, report["metrics"][name][metric], atol=1e-8, rtol=1e-8
        )

    # Resampling counts of distinct (truth, paired predictions) is equivalent to
    # sampling queries with replacement. Many queries share the same 3-NN votes.
    cells, counts = np.unique(
        np.column_stack([truth, *arms[1:]]), axis=0, return_counts=True
    )
    cosine, maxsim = np.hsplit(cells[:, 1:], 2)
    probs = counts / counts.sum()
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        weights = rng.multinomial(len(truth), probs)
        delta = score(metric, cells[:, 0], maxsim, weights) - score(
            metric, cells[:, 0], cosine, weights
        )
        if np.isfinite(delta):
            deltas.append(delta)
    if not deltas:
        raise ValueError(f"No defined bootstrap contrasts for {path.stem}")
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        "task": report["task"],
        "task_name": report["task_name"],
        "metric": metric,
        "n_train": report["n_train"],
        "n_test": report["n_test"],
        "historical_pooled_knn": float(historical[report["task_name"]][metric]),
        "mmseqs2": mmseqs_score(mmseqs.get(report["task"]), report, truth),
        **dict(zip(ARMS, points, strict=True)),
        "maxsim_minus_cosine": points[2] - points[1],
        "ci95_low": lo,
        "ci95_high": hi,
        "bootstrap_valid": len(deltas),
        "bootstrap_draws": n_boot,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE / "protbench_300m")
    parser.add_argument("--output", type=Path, help="Default: INPUT_DIR/summary.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with next(ARCHIVE.glob("*.csv")).open() as f:
        historical = {r["Task"]: r for r in csv.DictReader(f)}
    with (HERE.parent / "mmseqs_baseline.json").open() as f:
        mmseqs = {r["task_key"]: r for r in json.load(f)}
    rows = [
        summarize(path, historical, mmseqs, args.n_boot, args.seed)
        for path in sorted(args.input_dir.glob("*.json"))
    ]
    if not rows:
        parser.error("No completed task JSON files found")
    target = args.output or args.input_dir / "summary.csv"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / target.name
        with staging.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(staging, target)
    print(f"{len(rows)} tasks written to {target}")


if __name__ == "__main__":
    main()
