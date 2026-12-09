"""Test independent Pfam-fitted pooled and residue whitening on SCOPe-40.

Run from the full ICLR worktree on one GPU. The output directory defaults to
this script's directory. Each row in the NPZ uses the archived query order.
"""

import argparse
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.cwd()))
from rerank_300m import (
    ARCHIVE,
    CHECKPOINT,
    encode_residues,
    load_encoder,
    score_candidates,
)
from residue_whitening import save_transform, whiten_residues

from bootstrap_ci import boot_ci
from iclr_rebuttal.analyze import fit_transform, rank_cos
from iclr_rebuttal.replay_inputs import pfam_exclusions, read_inputs

ARM = "protsent_esmc_300m"
N_RESIDUE_FIT = 3000
DEPTHS = (10, 30)


@contextmanager
def elapsed(times, name):
    torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    times[name] = time.perf_counter() - start


def residue_transform(fit_tokens):
    # Same ridge and normalization as the archived frozen 150M residue control.
    fit = torch.cat(fit_tokens)
    mu = fit.mean(0)
    values, vectors = torch.linalg.eigh(torch.cov((fit - mu).T.double()))
    matrix = (vectors * values.clamp_min(1e-5).rsqrt()).float()
    return mu, matrix


def gallery(ranking, family, superfamily, task):
    if task == "family":
        return ranking, family[ranking] == family[:, None]
    near = family[ranking] == family[:, None]
    # Put excluded relatives after every admissible target, retaining cosine order.
    order = np.argsort(near, axis=1, kind="stable")
    ranked = np.take_along_axis(ranking, order, axis=1)
    allowed = family[ranked] != family[:, None]
    if allowed.sum(axis=1).min() < max(DEPTHS):
        raise ValueError("A remote-homology shortlist contains excluded targets")
    return ranked, allowed & (superfamily[ranked] == superfamily[:, None])


def average_precision_sum(relevance):
    ranks = np.arange(1, relevance.shape[1] + 1)
    return (relevance * relevance.cumsum(axis=1) / ranks).sum(axis=1)


def collect(scores, key, hit1, ap, eligible):
    scores[f"{key}|hit1"] = np.where(eligible, hit1, 0).astype(np.uint8)
    scores[f"{key}|ap"] = np.where(eligible, ap, 0)


@torch.inference_mode()
def evaluate(out, save_residue_transform=None):
    meta = read_inputs()
    family = np.asarray(meta["labels"]["scope_family"])
    superfamily = np.array([".".join(label.split(".")[:3]) for label in family])
    folder = ARCHIVE / "embeddings" / ARM
    dense = np.load(folder / "scope.npy")
    pfam = np.load(folder / "pfam_fit.npy", mmap_mode="r")
    keep = np.setdiff1d(np.arange(len(pfam)), pfam_exclusions())
    subset = keep[:N_RESIDUE_FIT]
    times = {}
    with elapsed(times, "load_checkpoint"):
        encoder = load_encoder()
    with elapsed(times, "encode_scope"):
        tokens, scope_check = encode_residues(meta["seqs"]["scope"], dense, encoder=encoder)
    with elapsed(times, "encode_residue_fit"):
        fit_seqs = [meta["seqs"]["pfam_fit"][i] for i in subset]
        fit_tokens, _ = encode_residues(fit_seqs, pfam[subset], encoder=encoder)
    del encoder
    fit_count = sum(len(t) for t in fit_tokens)
    with elapsed(times, "fit_residue_whitening"):
        mu, matrix = residue_transform(fit_tokens)
    del fit_tokens
    fit_digest = hashlib.sha256(json.dumps(fit_seqs, separators=(",", ":")).encode()).hexdigest()
    if save_residue_transform is not None:
        save_transform(save_residue_transform, mu, matrix, checkpoint=CHECKPOINT, fit_digest=fit_digest)
    with elapsed(times, "apply_residue_whitening"):
        white = [whiten_residues(t, mu, matrix) for t in tokens]
    # eigh orders PCs by ascending variance. Store the retained coordinates
    # contiguously and restore unit length after projecting to 128 dimensions.
    with elapsed(times, "cache_whitened_fp16"):
        half = [t.half() for t in white]
    with elapsed(times, "cache_whitened_128_fp16"):
        short = [F.normalize(t[:, -128:], dim=1).half() for t in white]
    caches = {"raw": tokens, "white": white, "white_fp16": half, "white128_fp16": short}
    with elapsed(times, "fit_pooled_whitening"):
        whiten_pool = fit_transform(pfam[keep], "full")
    with elapsed(times, "apply_pooled_whitening"):
        dense_white = whiten_pool(dense)

    scores = {}
    summary = {
        "gpu": torch.cuda.get_device_name(), "checkpoint": CHECKPOINT,
        "pooled_fit_domains": len(keep), "residue_fit_domains": len(subset), "residue_fit_sha256": fit_digest,
        "residue_fit_residues": fit_count, "scope_residues": sum(len(t) for t in tokens),
        "cached_residue_bytes": sum(t.numel() * t.element_size() for t in tokens),
        "bytes_by_cache": {name: sum(t.numel() * t.element_size() for t in cache)
                           for name, cache in caches.items()},
        "pooled_cosine_check": scope_check, "seconds": times, "metrics": {},
        "warm_top30_seconds": {},
    }
    with np.load(ARCHIVE / "analysis/per_query.npz") as archive:
        for pool_name, pool in (("raw", dense), ("white", dense_white)):
            with elapsed(times, f"full_cosine_rank_{pool_name}"):
                dense_ranking = rank_cos(pool)
            for task, archive_task in (("family", "scope"), ("other_family", "excl_superfamily")):
                ranking, relevance = gallery(dense_ranking, family, superfamily, task)
                nrel = relevance.sum(1)
                eligible = nrel != 0
                scores[f"{task}|eligible"] = eligible
                denominator = np.maximum(1, nrel)
                base_ap = average_precision_sum(relevance) / denominator
                base_key = f"{task}|{pool_name}|pooled"
                collect(scores, base_key, relevance[:, 0], base_ap, eligible)
                archive_pool = "raw" if pool_name == "raw" else "full@pfam"
                ref = f"{ARM}|{archive_task}|{archive_pool}|"
                np.testing.assert_array_equal(eligible, archive[ref + "eligible"])
                for metric in ("hit1", "ap"):
                    np.testing.assert_allclose(scores[base_key + "|" + metric][eligible].mean(),
                                               archive[ref + metric][eligible].mean(), atol=2e-5)
                candidates = ranking[:, :max(DEPTHS)]
                for res_name, cache in caches.items():
                    if pool_name == "white" and res_name.endswith("fp16"):
                        continue
                    key = f"{task}|{pool_name}|{res_name}"
                    with elapsed(times, "score_top30|" + key):
                        similarity = score_candidates(candidates, cache)
                    if pool_name == "raw" and res_name != "raw":
                        repeats = {}
                        for repeat in range(3):
                            with elapsed(repeats, repeat):
                                score_candidates(candidates, cache)
                        summary["warm_top30_seconds"][key] = list(repeats.values())
                    for depth in DEPTHS:
                        order = np.argsort(-similarity[:, :depth], axis=1, kind="stable")
                        previous = relevance[:, :depth]
                        rearranged = np.take_along_axis(previous, order, axis=1)
                        # Positives after the shortlist retain both rank and prefix count.
                        ap_change = (average_precision_sum(rearranged) -
                                     average_precision_sum(previous)) / denominator
                        collect(scores, f"{key}|{depth}", rearranged[:, 0], base_ap + ap_change, eligible)
    for key, values in scores.items():
        task, _, metric = key.partition("|")
        if metric != "eligible":
            summary["metrics"][key] = values[scores[task + "|eligible"]].mean().item()

    # Query-paired factorial comparisons at the original shortlist depth.
    summary["paired_top30"] = {}
    pairs = (("raw|white", "raw|raw"), ("white|raw", "raw|raw"),
             ("white|white", "white|raw"), ("white|white", "raw|white"),
             ("white|white", "raw|raw"), ("raw|white_fp16", "raw|white"),
             ("raw|white128_fp16", "raw|white"), ("raw|white128_fp16", "raw|white_fp16"))
    for task in ("family", "other_family"):
        eligible = scores[task + "|eligible"]
        for left, right in pairs:
            for metric in ("hit1", "ap"):
                a = scores[f"{task}|{left}|30|{metric}"].astype(float)
                b = scores[f"{task}|{right}|30|{metric}"].astype(float)
                summary["paired_top30"][f"{task}|{left} minus {right}|{metric}"] = boot_ci((a-b)[eligible])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "whitening_per_query.npz", **scores)
    (out / "whitening.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--save-residue-transform", type=Path, help="Save fitted mean and projection as NPZ.")
    args = parser.parse_args()
    evaluate(args.out, args.save_residue_transform)
