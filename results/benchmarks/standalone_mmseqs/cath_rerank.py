"""Transfer the fixed SCOPe cosine top-30 residue scorer to CATH-EAT superfamilies.

Run from the full ICLR worktree on a GPU. Supply the Pfam transform saved by
whitening_300m.py --save-residue-transform. Prints paired H-level outcomes.
"""
import argparse
import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
from rerank_300m import (
    ARCHIVE,
    CHECKPOINT,
    ResidueIndex,
    encode_residues,
    load_encoder,
    score_candidates,
)
from residue_whitening import load_transform, whiten_residues

from bootstrap_ci import boot_ci
from iclr_rebuttal.replay_inputs import PROTBENCH, pfam_exclusions, read_inputs

sys.path.append(str(PROTBENCH))
from cath_levels import nearest_neighbour
from cath_stratify import answerable_mask


@torch.inference_mode()
def evaluate(transform):
    meta = read_inputs()
    seqs, labels = meta["seqs"], meta["labels"]
    truth = np.asarray(labels["cath_test"]["cath_h"])
    families = np.asarray(labels["cath_lookup"]["cath_h"])
    keep = np.flatnonzero(answerable_mask(truth.tolist(), families.tolist()))
    arm = "protsent_esmc_300m"
    folder = ARCHIVE / "embeddings" / arm
    qt = np.load(folder / "cath_test.npy", mmap_mode="r")
    db = np.load(folder / "cath_lookup.npy", mmap_mode="r")
    euclidean = nearest_neighbour(qt, db)
    with np.load(ARCHIVE / "analysis/per_query.npz") as saved:
        np.testing.assert_array_equal(families[euclidean] == truth, saved[arm + "|cath|raw|cath_h"])
    assert len(keep) == 150 and (families[euclidean[keep]] == truth[keep]).sum() == 106

    # EAT uses Euclidean 1-NN. Transfer SCOPe's cosine shortlist and retain
    # both pooled baselines so their difference can be measured explicitly.
    q = qt[keep]
    sim = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (db / np.linalg.norm(db, axis=1, keepdims=True)).T
    candidates = np.argsort(-sim, axis=1, kind="stable")[:, :30].copy()
    del sim
    unique, local = np.unique(candidates, return_inverse=True)
    local = local.reshape(candidates.shape)
    encoder = load_encoder()
    qtoks, qcheck = encode_residues([seqs["cath_test"][i] for i in keep], q, encoder=encoder, as_index=True)
    dtoks, dcheck = encode_residues([seqs["cath_lookup"][i] for i in unique], db[unique], encoder=encoder, as_index=True)
    del encoder
    mu, matrix = load_transform(transform, checkpoint=CHECKPOINT, device="cuda")
    excluded = set(pfam_exclusions())
    fit = [s for i, s in enumerate(seqs["pfam_fit"]) if i not in excluded][:3000]
    fit_sha = hashlib.sha256(json.dumps(fit, separators=(",", ":")).encode()).hexdigest()
    with np.load(transform, allow_pickle=False) as saved:
        if str(saved["fit_sha256"]) != fit_sha:
            raise ValueError("Residue transform belongs to a different ordered set of Pfam domains")
    top = {"pooled_euclidean": euclidean[keep], "pooled_cosine": candidates[:, 0]}
    for name, dims in (("raw", None), ("white", matrix.shape[1]), ("white_fp16", matrix.shape[1]),
                       ("white128_fp16", 128)):
        qi, di = qtoks, dtoks
        if dims is not None:
            projection = matrix[:, -dims:]
            query_vecs = whiten_residues(qtoks.values, mu, projection)
            doc_vecs = whiten_residues(dtoks.values, mu, projection)
            if name.endswith("_fp16"):
                query_vecs, doc_vecs = query_vecs.half(), doc_vecs.half()
            qi, di = ResidueIndex(query_vecs, qtoks.offsets), ResidueIndex(doc_vecs, dtoks.offsets)
        scores = score_candidates(local, di, queries=qi.rows())
        top[name] = candidates[np.arange(len(keep)), np.argmax(scores, axis=1)]
    correct = {k: (families[v] == truth[keep]).astype(np.int8) for k, v in top.items()}
    comparisons = [("raw", "pooled_cosine"), ("white", "pooled_cosine"), ("white", "raw"),
                   ("white_fp16", "white"), ("white_fp16", "pooled_cosine"),
                   ("white128_fp16", "white"), ("white128_fp16", "pooled_cosine"), ("white", "pooled_euclidean")]
    return {
        "checkpoint": CHECKPOINT, "residue_fit_sha256": fit_sha, "shortlist_k": 30,
        "n_database": len(db), "n_queries": len(keep), "encoded_candidate_count": len(unique),
        "candidate_oracle_correct": int((families[candidates] == truth[keep, None]).any(1).sum()),
        "pooled_cosine_checks": {"query": qcheck, "candidate": dcheck},
        "number_correct": {k: int(v.sum()) for k, v in correct.items()},
        "paired_differences": {f"{a}_minus_{b}": list(boot_ci(correct[a] - correct[b])) for a, b in comparisons},
        "query_ids": np.asarray(labels["cath_test_id"])[keep].tolist(),
        "lookup_indices_at_rank_one": {k: v.tolist() for k, v in top.items()},
        "per_query_correct": {k: v.tolist() for k, v in correct.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residue-transform", required=True, type=Path)
    with redirect_stdout(sys.stderr):
        result = evaluate(parser.parse_args().residue_transform)
    print(json.dumps(result, allow_nan=False))
