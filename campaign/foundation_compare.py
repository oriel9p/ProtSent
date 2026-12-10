"""Select a training arm or a checkpoint from paired development predictions."""

import argparse
import json
import os
import tempfile
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

MARGIN = 0.005
RETENTION = 0.010
STAGE_TIE = 0.05
TASKS = ("solubility", "disprot", "afdb")
RESAMPLES = 5000
SEED = 19


def auc_placements(y, p):
    """Each positive's success against all negatives and vice versa, half credit for ties."""
    pos, neg = p[y == 1], p[y == 0]
    sn, sp = np.sort(neg), np.sort(pos)
    rank = (sn.searchsorted(pos, "left") + sn.searchsorted(pos, "right")) / (
        2 * len(neg)
    )
    reverse = 1 - (sp.searchsorted(neg, "left") + sp.searchsorted(neg, "right")) / (
        2 * len(pos)
    )
    return rank, reverse


def auc_contrast(labels, direct, projected):
    a, b = auc_placements(labels, direct), auc_placements(labels, projected)
    delta = b[0].mean() - a[0].mean()
    # Paired DeLong variance for two AUCs on the same positive and negative proteins.
    se = np.sqrt(sum((v - u).var(ddof=1) / len(v) for u, v in zip(a, b, strict=True)))
    return delta, [delta - 1.95996398454 * se, delta + 1.95996398454 * se]


def mcc(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.divide(
        tp * tn - fp * fn, denom, out=np.zeros_like(denom), where=denom > 0
    )


def resample_units(n):
    return np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))


def disorder_contrast(labels, lengths, direct, projected):
    # Resample whole proteins to retain the dependence among their residues.
    if np.any(lengths <= 0) or lengths.sum() != len(labels):
        raise ValueError("DisProt sequence lengths do not span the prediction vectors")
    start = np.r_[0, np.cumsum(lengths[:-1])]
    index = resample_units(len(start))
    scores, samples = [], []
    for pred in (direct, projected):
        codes = 2 * labels.astype(int) + pred.astype(int)
        counts = np.stack(
            [np.add.reduceat((codes == c).astype(float), start) for c in range(4)],
            axis=1,
        )
        scores.append(mcc(counts.sum(axis=0)))
        samples.append(mcc(counts[index].sum(axis=1)))
    return scores[1] - scores[0], np.quantile(samples[1] - samples[0], [0.025, 0.975])


def map_contrast(groups, direct, projected):
    # The original MAP gives equal weight to queries. Resample whole structural groups.
    delta = projected - direct
    _, ids = np.unique(groups, return_inverse=True)
    counts = np.bincount(ids)
    sums = np.bincount(ids, weights=delta)
    index = resample_units(len(counts))
    draws = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    return delta.mean(), np.quantile(draws, [0.025, 0.975])


def compare_task(task, paths, reports, names):
    a, b = (report["tasks"][task] for report in reports)
    for key in (
        ("validation_digest",)
        if task == "afdb"
        else ("validation_digest", "train_digest")
    ):
        if a[key] != b[key]:
            raise ValueError(f"{task} {key} differs between pilots")
    with (
        np.load(paths[0] / f"{task}-predictions.npz") as left,
        np.load(paths[1] / f"{task}-predictions.npz") as right,
    ):
        for key in (
            ("sequence_sha256", "labels")
            if task == "afdb"
            else ("sequence_sha256", "labels", "lengths")
        ):
            if not np.array_equal(left[key], right[key]):
                raise ValueError(f"{task} {key} differs between pilots")
        labels = left["labels"]
        if task == "afdb":
            keys = ["search" if r["projection"] else "features" for r in reports]
            delta, ci = map_contrast(
                labels, left[keys[0] + "_ap"], right[keys[1] + "_ap"]
            )
            direct_score, projected_score = (
                a["scores"][keys[0]]["map"],
                b["scores"][keys[1]]["map"],
            )
        elif task == "disprot":
            delta, ci = disorder_contrast(
                labels, left["lengths"], left["features"], right["features"]
            )
            direct_score, projected_score = (
                a["scores"]["features"],
                b["scores"]["features"],
            )
        else:
            delta, ci = auc_contrast(labels, left["features"], right["features"])
            direct_score, projected_score = (
                a["scores"]["features"],
                b["scores"]["features"],
            )
    if not np.isclose(delta, projected_score - direct_score, atol=1e-9) or not np.all(
        np.isfinite(ci)
    ):
        raise ValueError(
            f"{task} saved predictions disagree with scores or produced an undefined interval"
        )
    return {
        names[0]: direct_score,
        names[1]: projected_score,
        "delta": float(delta),
        "paired_95_ci": [float(k) for k in ci],
        "material_gain": bool(delta >= MARGIN and ci[0] > 0),
        "retained": bool(delta >= -RETENTION and not (delta <= -MARGIN and ci[1] < 0)),
    }


def training_exposure(report):
    readouts = json.loads((Path(report["model"]) / "readouts.json").read_text())
    return {k: readouts[k] for k in ("step", "pair_tokens", "mlm_tokens")}


def logged_batches(paths, step):
    rows = {}
    for path in paths:
        with path.open() as handle:
            for line in handle:
                if '"global_pair_sha256"' not in line:
                    continue
                event = json.loads(line[line.index("{") :])
                if event.get("event") != "progress" or event["step"] > step:
                    continue
                row = {
                    k: event[k]
                    for k in (
                        "global_pair_sha256",
                        "pairs_offset",
                        "mlm_offset",
                        "pair_tokens",
                        "mlm_tokens",
                    )
                }
                if rows.setdefault(event["step"], row) != row:
                    raise ValueError(
                        f"Conflicting exposure records at step {event['step']} in {path}"
                    )
    return rows


def matched_batches(log_paths, exposure):
    step = exposure["step"]
    direct, projected = (logged_batches(paths, step) for paths in log_paths)
    if step not in projected:
        raise ValueError(f"Projected logs lack final checkpoint step {step}")
    differences = sorted(k for k in projected if direct.get(k) != projected[k])
    if differences:
        raise ValueError(
            f"Missing or different direct global batch records at projected steps {differences[:5]}"
        )
    for key in ("pair_tokens", "mlm_tokens"):
        if projected[step][key] != exposure[key]:
            raise ValueError(
                f"Final logged {key} disagrees with checkpoint exposure at step {step}"
            )
    return projected


def paired_results(paths, reports, names):
    if reports[0]["max_input_tokens"] != reports[1]["max_input_tokens"]:
        raise ValueError("Different evaluation input token caps")
    return {t: compare_task(t, paths, reports, names) for t in TASKS}


def compare(paths, reports, names):
    metrics = paired_results(paths, reports, names)
    gains = [t for t, result in metrics.items() if result["material_gain"]]
    unresolved = [t for t, result in metrics.items() if not result["retained"]]
    replace = bool(gains) and not unresolved
    if replace:
        reason = (
            f"{names[1]} improves {', '.join(gains)} and retains the other outcomes."
        )
    elif unresolved:
        reason = f"{names[1]} did not establish retention on {', '.join(unresolved)}."
    else:
        reason = f"No gain for {names[1]} cleared the practical margin."
    return {
        "winner": names[int(replace)],
        "checkpoint": reports[int(replace)]["model"],
        "reason": reason,
        "margin": MARGIN,
        "point_retention_margin": RETENTION,
        "bootstrap_resamples": RESAMPLES,
        "seed": SEED,
        "metrics": metrics,
        "arms": dict(zip(names, reports, strict=True)),
    }


def select(direct, projected, log_paths=None):
    paths = [direct, projected]
    reports = [json.loads((p / "metrics.json").read_text()) for p in paths]
    if [r["projection"] for r in reports] != [False, True]:
        raise ValueError(
            "Expected a direct checkpoint and a projected checkpoint in that order"
        )
    exposures = [training_exposure(r) for r in reports]
    if exposures[0] != exposures[1]:
        raise ValueError(f"Different A/B training exposure: {exposures}")
    exposure = exposures[0]
    if log_paths:
        exposure["matched_progress"] = matched_batches(log_paths, exposure)
    decision = compare(paths, reports, ["direct", "projected"])
    decision["matched_training_exposure"] = exposure
    return decision


def task_scores(report):
    tasks = report["tasks"]
    key = "search" if report["projection"] else "features"
    return np.array(
        [
            tasks["solubility"]["scores"]["features"],
            tasks["disprot"]["scores"]["features"],
            tasks["afdb"]["scores"][key]["map"],
        ]
    )


def select_stages(paths, reference_paths):
    reports = [json.loads((p / "metrics.json").read_text()) for p in paths]
    exposures = [training_exposure(r) for r in reports]
    if len(reports) < 2 or len({r["projection"] for r in reports}) != 1:
        raise ValueError("Pass at least two development outputs for the same arm")
    for earlier, later in pairwise(exposures):
        if any(later[k] <= earlier[k] for k in ("step", "pair_tokens", "mlm_tokens")):
            raise ValueError(
                "Pass successive checkpoints in order of strictly increasing training exposure"
            )
    refs = [json.loads((p / "metrics.json").read_text()) for p in reference_paths]
    for report in refs:
        for task in TASKS:
            for field in (
                ("validation_digest",)
                if task == "afdb"
                else ("validation_digest", "train_digest")
            ):
                if report["tasks"][task][field] != reports[0]["tasks"][task][field]:
                    raise ValueError(
                        f"Reference {task} {field} differs from selected panel"
                    )
        if report["max_input_tokens"] != reports[0]["max_input_tokens"]:
            raise ValueError("Reference input cap differs from selected panel")
    reference_scores = np.stack([task_scores(r) for r in refs])
    gaps = np.abs(reference_scores[1] - reference_scores[0])
    if not np.all(np.isfinite(gaps) & (gaps > 0)):
        raise ValueError(
            "Each development task needs a nonzero finite vanilla vs archived gap"
        )
    scores = np.stack([task_scores(r) for r in reports])
    if not np.isfinite(scores).all():
        raise ValueError("Undefined stage score")
    progress = ((scores - np.min(reference_scores, axis=0)) / gaps).mean(axis=1)
    frontier = [
        i
        for i, row in enumerate(scores)
        if not np.any(np.all(scores >= row, axis=1) & np.any(scores > row, axis=1))
    ]
    best = max(progress[i] for i in frontier)
    selected = next(i for i in frontier if progress[i] >= best - STAGE_TIE)
    names = [f"step_{s['step']}" for s in exposures]
    contrasts = []
    for i, j in combinations(range(len(paths)), 2):
        pair = [names[i], names[j]]
        contrasts.append(
            {
                "earlier": pair[0],
                "later": pair[1],
                "metrics": paired_results(
                    [paths[i], paths[j]], [reports[i], reports[j]], pair
                ),
            }
        )
    return {
        "winner": names[selected],
        "checkpoint": reports[selected]["model"],
        "reason": f"{names[selected]} is the earliest Pareto-optimal stage within {STAGE_TIE:g} of the best mean progress in reference-gap units.",
        "stage_tie_margin": STAGE_TIE,
        "frontier": [names[i] for i in frontier],
        "reference_gaps": dict(zip(TASKS, gaps.tolist(), strict=True)),
        "references": dict(zip(("vanilla", "archived"), refs, strict=True)),
        "paired_comparisons": contrasts,
        "stages": {
            name: {
                "report": report,
                "training_exposure": exp,
                "mean_progress": float(avg),
            }
            for name, report, exp, avg in zip(
                names, reports, exposures, progress, strict=True
            )
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--direct", type=Path)
    mode.add_argument(
        "--stages",
        nargs="+",
        type=Path,
        help="Development outputs in chronological order for the selected arm",
    )
    ap.add_argument("--projected", type=Path)
    ap.add_argument(
        "--vanilla",
        type=Path,
        help="Vanilla reference development output for final checkpoint selection",
    )
    ap.add_argument(
        "--archived",
        type=Path,
        help="Archived ProtSent reference development output for final checkpoint selection",
    )
    ap.add_argument("--direct-log", type=Path, nargs="+", action="extend")
    ap.add_argument("--projected-log", type=Path, nargs="+", action="extend")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    logs = [args.direct_log, args.projected_log]
    if args.stages is not None:
        if args.projected or any(logs):
            ap.error("--stages takes development directories for one arm")
        if not args.vanilla or not args.archived:
            ap.error("--stages requires --vanilla and --archived reference results")
        decision = select_stages(args.stages, [args.vanilla, args.archived])
        checkpoint = Path(decision["checkpoint"]).resolve()
        run_root = args.output.parent.resolve()
        if checkpoint.is_relative_to(run_root):
            decision["checkpoint_relative"] = str(checkpoint.relative_to(run_root))
        decision["checkpoint_sha256"] = decision["stages"][decision["winner"]][
            "report"
        ]["checkpoint_sha256"]
    else:
        if args.vanilla or args.archived:
            ap.error("--vanilla and --archived are used with --stages")
        if not args.projected or any(logs) != all(logs):
            ap.error("--direct needs --projected; supply both training logs together")
        decision = select(args.direct, args.projected, logs if all(logs) else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, delete=False
    ) as tmp:
        json.dump(decision, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
        os.fchmod(tmp.fileno(), 0o640)
    os.replace(tmp.name, args.output)
    print(decision["winner"], decision["reason"], decision["checkpoint"])


if __name__ == "__main__":
    main()
