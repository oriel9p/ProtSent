"""Run from the ProtSent repository root with its full ICLR archive on one GPU.

Write the results to stdout. Alignment enters only after model ranking, for
paired evaluation. Each query keeps its original cosine order after rank 30.
"""
import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path.cwd()))
from bootstrap_ci import boot_ci, per_query_metrics
from protein_benchmark_suite import load_model

ARCHIVE = Path("results/iclr_rebuttal")
CHECKPOINT = "/storage/users/ddofer/protsent_models/protsent_esmc_300m_v2/final"
PREFIX = "protsent_esmc_300m|scope|raw|"
SCOPE_DIGEST = "7d06c3eea9c4e0df9d1bae8fab1515d83ddb0bdce9ca689952a62475d6e7d1aa"


@torch.inference_mode()
def encode_residues(sequences, dense):
    (tokenizer, model), _, _ = load_model(CHECKPOINT, device="cuda")
    model.eval()
    tokens = [None] * len(sequences)
    pooled_cosines = []
    order = np.argsort([len(s) for s in sequences])
    for start in range(0, len(order), 16):
        batch = order[start:start + 16]
        # Preserve both boundary tokens within the archive's 1,024-token cap.
        seqs = [sequences[i][:1022] for i in batch]
        inputs = tokenizer(seqs, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024).to("cuda")
        result = model(**inputs, return_dict=True)
        hidden = result.last_hidden_state
        mask = inputs["attention_mask"].bool()
        ids = inputs["input_ids"]
        pooled = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1)[:, None]
        expected = torch.from_numpy(dense[batch]).to("cuda")
        pooled_cosines.extend(F.cosine_similarity(pooled, expected).tolist())
        for j, (index, sequence) in enumerate(zip(batch, seqs)):
            active_ids = ids[j, mask[j]]
            assert active_ids[0].item() == 0 and active_ids[-1].item() == 2
            assert active_ids.numel() == len(sequence) + 2, "truncated or split residue"
            assert not torch.isin(active_ids[1:-1], active_ids.new_tensor([0, 1, 2])).any()
            residues = hidden[j, mask[j]][1:-1].float()
            tokens[index] = F.normalize(residues, dim=1)
    if np.median(pooled_cosines) < .99:
        raise RuntimeError(f"Re-encoded pooled vectors disagree: median cosine {np.median(pooled_cosines)}")
    return tokens, {"min": min(pooled_cosines), "median": float(np.median(pooled_cosines))}


@torch.inference_mode()
def rerank(ranking, tokens):
    result = ranking.copy()
    for query, row in enumerate(ranking):
        candidates = row[:30]
        docs = [tokens[t] for t in candidates]
        padded = pad_sequence(docs, batch_first=True)
        lengths = torch.tensor([len(d) for d in docs], device=padded.device)
        padding = torch.arange(padded.size(1), device=padded.device) >= lengths[:, None]
        similarity = tokens[query] @ padded.transpose(1, 2)
        scores = similarity.masked_fill(padding[:, None, :], -torch.inf).amax(2).sum(1)
        assert torch.isfinite(scores).all()
        result[query, :30] = candidates[np.argsort(-scores.cpu().numpy(), kind="stable")]
    return result


def main():
    meta = json.loads((ARCHIVE / "embeddings/inputs.json").read_text())
    sequences = meta["seqs"]["scope"]
    digest = hashlib.sha256(json.dumps(sequences, separators=(",", ":")).encode()).hexdigest()
    assert digest == SCOPE_DIGEST
    families = np.asarray(meta["labels"]["scope_family"])
    dense = np.load(ARCHIVE / "embeddings/protsent_esmc_300m/scope.npy")
    unit = dense / np.linalg.norm(dense, axis=1, keepdims=True)
    similarities = unit @ unit.T
    np.fill_diagonal(similarities, -np.inf)
    ranking = np.argsort(-similarities, axis=1)[:, :-1]
    baseline = per_query_metrics(ranking, families)
    with np.load(ARCHIVE / "analysis/per_query.npz") as reference:
        for metric in ("hit1", "ap", "eligible"):
            np.testing.assert_allclose(baseline[metric], reference[PREFIX + metric], atol=1e-6)
    tokens, pooled_check = encode_residues(sequences, dense)
    scored = per_query_metrics(rerank(ranking, tokens), families)
    eligible = baseline["eligible"]
    np.testing.assert_array_equal(scored["hit30"], baseline["hit30"])
    aligned = np.load(ARCHIVE / "mmseqs_scope/mmseqs_strict.npz")
    np.testing.assert_array_equal(eligible, aligned["eligible"])
    strong = np.zeros(len(sequences), bool)
    for line in (ARCHIVE / "mmseqs_scope/hits.tsv").read_text().splitlines():
        q, t, evalue, _ = line.split()
        if q != t and float(evalue) <= 1e-5:
            strong[int(q)] = True
    results = {}
    for name, keep in [("all", eligible), ("strong_mmseqs", eligible & strong),
                       ("other", eligible & ~strong)]:
        scores = {"n": int(keep.sum())}
        for metric in ("hit1", "ap"):
            scores[metric] = {
                "model": float(scored[metric][keep].mean()),
                "dense": float(baseline[metric][keep].mean()),
                "mmseqs2": float(aligned[metric][keep].mean()),
                "minus_dense_ci": boot_ci((scored[metric] - baseline[metric])[keep]),
                "minus_mmseqs2_ci": boot_ci((scored[metric] - aligned[metric])[keep]),
            }
        results[name] = scores
    return {"checkpoint": CHECKPOINT, "scope_sha256": digest, "shortlist": 30,
            "sequences_capped_at_1022_residues": sum(len(s) > 1022 for s in sequences),
            "gpu": torch.cuda.get_device_name(), "pooled_cosine_check": pooled_check,
            "results": results, "per_query": {k: scored[k].tolist() for k in ("hit1", "ap")}}


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        output = main()
    print(json.dumps(output, allow_nan=False))
