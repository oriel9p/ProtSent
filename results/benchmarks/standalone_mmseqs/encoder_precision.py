"""Compare FP32 and BF16 queries against the same resident SCOPe gallery."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rerank_300m import (
    ARCHIVE,
    ResidueIndex,
    boot_ci,
    encode_residues,
    load_encoder,
    per_query_metrics,
    score_candidates,
)
from residue_whitening import whiten_residues
from time_rerank_300m import time_online, timed
from whitening_300m import (
    N_RESIDUE_FIT,
    pfam_exclusions,
    read_inputs,
    residue_transform,
)


@torch.inference_mode()
def benchmark():
    meta = read_inputs()
    sequences = meta["seqs"]["scope"]
    families = np.asarray(meta["labels"]["scope_family"])
    folder = ARCHIVE / "embeddings/protsent_esmc_300m"
    dense = np.load(folder / "scope.npy")
    pfam = np.load(folder / "pfam_fit.npy", mmap_mode="r")
    fit_ids = np.setdiff1d(np.arange(len(pfam)), pfam_exclusions())[:N_RESIDUE_FIT]

    encoder = load_encoder()
    fit_sequences = [meta["seqs"]["pfam_fit"][i] for i in fit_ids]
    fit, _ = encode_residues(fit_sequences, pfam[fit_ids], encoder)
    transform = residue_transform(fit)
    del fit
    raw, _ = encode_residues(sequences, dense, encoder, as_index=True)
    target = ResidueIndex(whiten_residues(raw.values, *transform).half(), raw.offsets)
    del raw
    pool = dense / np.linalg.norm(dense, axis=1, keepdims=True)
    pool_gpu = torch.from_numpy(pool).cuda()
    results = {"gpu": torch.cuda.get_device_name(), "encoder": {}}
    predictions = {}
    for name, query_encoder in (("fp32", encoder), ("bf16", load_encoder(torch.bfloat16))):
        encode_residues(sequences[:16], dense[:16], query_encoder)
        query_pool = np.empty_like(dense)
        times = []
        for _ in range(3):
            (queries, check), seconds = timed(encode_residues, sequences, dense, query_encoder,
                                             as_index=True, pooled_out=query_pool)
            times.append(seconds)
        query_pool /= np.linalg.norm(query_pool, axis=1, keepdims=True)
        similarities = query_pool @ pool.T
        np.fill_diagonal(similarities, -np.inf)
        ranking = np.argsort(-similarities, axis=1, kind="stable")[:, :-1]
        candidates = ranking[:, :30]
        whitened = ResidueIndex(whiten_residues(queries.values, *transform).half(), queries.offsets)
        scores = score_candidates(candidates, target, queries=whitened.rows())
        ranking[:, :30] = np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable"), axis=1)
        metrics = per_query_metrics(ranking, families)
        eligible = metrics["eligible"]
        predictions[name] = metrics
        results["encoder"][name] = {
            "checked_encode_2207_seconds": times,
            "single_query": time_online(sequences, query_encoder, pool_gpu, target, 30, transform),
            "pooled_cosine_check": check,
            **{k: float(metrics[k][eligible].mean()) for k in ("hit1", "ap")},
        }
    results["bf16_minus_fp32"] = {
        k: boot_ci((predictions["bf16"][k] - predictions["fp32"][k])[eligible]) for k in ("hit1", "ap")
    }
    results["changed_top_hit_correctness"] = int(np.count_nonzero(
        predictions["bf16"]["hit1"][eligible] != predictions["fp32"]["hit1"][eligible]
    ))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = benchmark()
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
