"""Compare three ESM-C 300M checkpoints under matched SCOPe MaxSim scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rerank_300m import (
    ARCHIVE,
    CHECKPOINT,
    ResidueIndex,
    boot_ci,
    encode_residues,
    load_encoder,
    load_model,
    score_candidates,
)
from residue_whitening import whiten_residues
from whitening_300m import (
    average_precision_sum,
    collect,
    gallery,
    pfam_exclusions,
    rank_cos,
    read_inputs,
    residue_transform,
)

MODELS = {
    "esmc_300m": "Synthyra/ESMplusplus_small",
    "ismc_300m": "/storage/models/ISM-C-300M",
    "protsent_esmc_300m": CHECKPOINT,
}
DEPTH = 30


@torch.inference_mode()
def evaluate(arm, out):
    meta = read_inputs()
    families = np.asarray(meta["labels"]["scope_family"])
    superfamilies = np.asarray([".".join(f.split(".")[:3]) for f in families])
    sequences = meta["seqs"]["scope"]
    fit_ids = np.setdiff1d(np.arange(len(meta["seqs"]["pfam_fit"])), pfam_exclusions())[:3000]
    fit_sequences = [meta["seqs"]["pfam_fit"][i] for i in fit_ids]
    emb = ARCHIVE / "embeddings"
    common_rank = rank_cos(np.load(emb / "protsent_esmc_300m/scope.npy"))
    results = {}
    checkpoint = MODELS[arm]
    encoder = load_encoder() if arm == "protsent_esmc_300m" else load_model(checkpoint, device="cuda")[0]
    dense = np.load(emb / arm / "scope.npy")
    index, check = encode_residues(sequences, dense, encoder, as_index=True)
    fit_path = emb / arm / "pfam_fit.npy"
    fit_pool = np.load(fit_path, mmap_mode="r")[fit_ids] if fit_path.exists() else None
    fit_tokens, _ = encode_residues(fit_sequences, fit_pool, encoder)
    mean, projection = residue_transform(fit_tokens)
    del fit_tokens, encoder
    white = ResidueIndex(whiten_residues(index.values, mean, projection).half(), index.offsets)
    own_rank = rank_cos(dense)
    for task in ("family", "other_family"):
        for pool_name, ranks in (("own", own_rank), ("protsent", common_rank)):
            ranking, rel = gallery(ranks, families, superfamilies, task)
            eligible = rel.any(axis=1)
            results[f"{task}|eligible"] = eligible
            size = np.maximum(1, rel.sum(axis=1))
            ap = average_precision_sum(rel) / size
            root = f"{task}|{arm}|{pool_name}"
            collect(results, root + "|pooled", rel[:, 0], ap, eligible)
            shortlist = rel[:, :DEPTH]
            for name, cache in (("raw", index), ("white_fp16", white)):
                score = score_candidates(ranking[:, :DEPTH], cache)
                order = np.argsort(-score, axis=1, kind="stable")
                reordered = np.take_along_axis(shortlist, order, axis=1)
                delta_ap = (average_precision_sum(reordered) - average_precision_sum(shortlist)) / size
                collect(results, root + "|" + name, reordered[:, 0], ap + delta_ap, eligible)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{arm}.npz", **results)
    (out / f"{arm}.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "pooled_cosine": check}) + "\n")


def compare(out):
    results, checks = {}, {}
    for arm in MODELS:
        with np.load(out / f"{arm}.npz") as saved:
            for key in saved:
                if key in results:
                    np.testing.assert_array_equal(results[key], saved[key])
                results[key] = saved[key]
        checks[arm] = json.loads((out / f"{arm}.json").read_text())
    np.savez_compressed(out / "matched_300m_per_query.npz", **results)
    means, paired = {}, {}
    for key, values in results.items():
        task = key.split("|", 1)[0]
        eligible = results[f"{task}|eligible"]
        if key.endswith("|eligible"):
            continue
        means[key] = float(values[eligible].mean())
        if "|protsent_esmc_300m|" not in key:
            control = key.replace("|esmc_300m|", "|protsent_esmc_300m|").replace(
                "|ismc_300m|", "|protsent_esmc_300m|")
            paired[key] = boot_ci((results[control].astype(float) - values)[eligible])
    summary = {"encoders": checks, "residue_fit_domains": 3000, "top_k": DEPTH, "means": means, "protsent_minus_arm": paired}
    (out / "matched_300m.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", choices=MODELS, help="Evaluate one checkpoint. Omit to gather the three runs.")
    args = parser.parse_args()
    if args.arm:
        evaluate(args.arm, args.out)
    else:
        compare(args.out)
