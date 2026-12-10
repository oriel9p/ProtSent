"""Score pooled-protein whitening on the held-out AFDB development gallery.

From the repository root, using the foundation environment:
    python -m results.benchmarks.foundation_300m.whitening_dev /path/to/dev_eval > whitening_dev.json

Add --export-vanilla /path/to/whitening_head to save a trainable Sentence Transformers
Dense layer. Load it with Dense.load(path) and pass the original residue mean as
sentence_embedding. The layer returns the whitened vector under search_embedding.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sentence_transformers.base.modules import Dense

from campaign.foundation_compare import RESAMPLES, SEED, auc_contrast, map_contrast
from campaign.foundation_dev import rank_gallery, score_probes
from iclr_rebuttal.analyze import whitening_matrix

STAGES = ("vanilla-esmc300", "projected-144", "first-draw", "archived-protsent300")
EIGENVALUE_FLOOR = 1e-5


def export_head(destination, mean, matrix, metadata):
    layer = Dense(
        *matrix.shape,
        activation_function=torch.nn.Identity(),
        init_weight=torch.as_tensor(matrix.T.copy(), dtype=torch.float32),
        init_bias=torch.as_tensor((-mean @ matrix).ravel(), dtype=torch.float32),
        module_output_name="search_embedding",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        head = Path(temp) / "head"
        head.mkdir()
        layer.save(str(head))
        (head / "model.safetensors").chmod(0o640)
        (head / "calibration.json").write_text(json.dumps(metadata, indent=2) + "\n")
        head.rename(destination)


def solubility_probe(folder, report, mean, matrix, scratch):
    task = report["tasks"]["solubility"]
    panels = []
    for split, digest in (
        ("train", task["train_digest"]),
        ("validation", task["validation_digest"]),
    ):
        with np.load(folder / f"solubility-{split}-{digest[:16]}.npz") as cache:
            rows = dict(cache)
        rows["search"] = (rows["features"] - mean) @ matrix
        panels.append(rows)
    scores = score_probes(*panels, "solubility", scratch)
    with np.load(scratch / "solubility-predictions.npz") as pred:
        delta, ci = auc_contrast(pred["labels"], pred["features"], pred["search"])
    return {
        "probe": "Standardized logistic regression, trained separately per readout",
        "validation_digest": task["validation_digest"],
        "train_proteins": len(panels[0]["labels"]),
        "validation_proteins": len(panels[1]["labels"]),
        "auc": {"raw": scores["features"], "whitened": scores["search"]},
        "paired_delong_change_from_raw": [float(delta), *map(float, ci)],
    }


def compare_checkpoint(folder, scratch, export=None):
    report = json.loads((folder / "metrics.json").read_text())
    fit_digest = report["tasks"]["solubility"]["train_digest"]
    gallery_digest = report["tasks"]["afdb"]["validation_digest"]
    key = "search" if report["projection"] else "features"
    with (
        np.load(folder / f"solubility-train-{fit_digest[:16]}.npz") as train,
        np.load(folder / f"afdb-dev-{gallery_digest[:16]}.npz") as dev,
        np.load(folder / "afdb-predictions.npz") as original,
    ):
        ids, groups = dev["sequence_sha256"], dev["labels"]
        np.testing.assert_array_equal(original["sequence_sha256"], ids)
        np.testing.assert_array_equal(original["labels"], groups)
        fit_ids, first = np.unique(train["sequence_sha256"], return_index=True)
        overlap = np.isin(fit_ids, ids)
        fit = train[key][np.sort(first[~overlap])]
        mean = fit.mean(axis=0, keepdims=True)
        matrix = whitening_matrix(fit - mean, EIGENVALUE_FLOOR)
        centered = dev[key] - mean
        scores = {"raw": report["tasks"]["afdb"]["scores"][key]}
        per_query = {"raw": {m: original[f"{key}_{m}"] for m in ("ap", "r1")}}
        for mode, transformed in (
            ("centered", centered),
            ("whitened", centered @ matrix),
        ):
            scores[mode] = rank_gallery(
                {"features": transformed, "labels": groups, "sequence_sha256": ids},
                scratch,
            )["features"]
            with np.load(scratch / "afdb-predictions.npz") as pred:
                per_query[mode] = {m: pred[f"features_{m}"] for m in ("ap", "r1")}

    diffs = {}
    for mode in ("centered", "whitened"):
        diffs[mode] = {}
        for key_in, metric in (("ap", "map"), ("r1", "r1")):
            delta, ci = map_contrast(
                groups, per_query["raw"][key_in], per_query[mode][key_in]
            )
            diffs[mode][metric] = [float(delta), *ci.tolist()]

    result = {
        "checkpoint_sha256": report["checkpoint_sha256"],
        "fit_split_digest": fit_digest,
        "gallery_split_digest": gallery_digest,
        "readout": "projected_search_vector" if key == "search" else "residue_mean",
        "unique_calibration_proteins": len(fit),
        "exact_gallery_matches_excluded": int(overlap.sum()),
        "gallery_proteins": len(ids),
        "gallery_groups": len(np.unique(groups)),
        "scores": scores,
        "paired_change_from_raw": diffs,
    }
    if folder.name == "vanilla-esmc300":
        result["solubility_linear_probe"] = solubility_probe(
            folder, report, mean, matrix, scratch
        )
    if export is not None:
        export_head(
            export,
            mean,
            matrix,
            {
                "checkpoint_sha256": report["checkpoint_sha256"],
                "input": "Unnormalized vanilla ESM-C residue mean",
                "fit_source": "Solubility training proteins without labels",
                "fit_split_digest": fit_digest,
                "calibration_proteins": len(fit),
                "eigenvalue_floor": EIGENVALUE_FLOOR,
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev_eval", type=Path)
    parser.add_argument(
        "--export-vanilla",
        type=Path,
        metavar="DIRECTORY",
        help="Save the fitted vanilla search layer in a new directory",
    )
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        stages = {
            s: compare_checkpoint(
                args.dev_eval / s,
                Path(temp),
                args.export_vanilla if s == "vanilla-esmc300" else None,
            )
            for s in STAGES
        }
    if (
        len(
            {
                (s["fit_split_digest"], s["gallery_split_digest"])
                for s in stages.values()
            }
        )
        != 1
    ):
        raise ValueError("Checkpoint comparisons use different development proteins")
    result = {
        "calibration": "Per-checkpoint pooled embeddings of solubility training proteins, without labels",
        "evaluation": "AFDB development gallery, leave-one-out cosine ranking; vanilla also evaluated on solubility validation",
        "whitening": "Full-rank PCA whitening, covariance eigenvalue floor 1e-5",
        "uncertainty": "AFDB paired bootstrap over Foldseek groups, query-weighted mean. Solubility uses paired DeLong.",
        "interval_format": ["difference", "lower_95", "upper_95"],
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": SEED,
        "stages": stages,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
