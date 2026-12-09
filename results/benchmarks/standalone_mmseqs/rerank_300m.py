"""Run from the ProtSent repository root with its full ICLR archive on one GPU.

Write the results to stdout. Alignment enters only after model ranking, for
paired evaluation. Each query keeps its original cosine order after rank 30.
"""
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.cwd()))
from bootstrap_ci import boot_ci, per_query_metrics
from iclr_rebuttal.replay_inputs import ARCHIVE, SPLIT_DIGESTS
from protein_benchmark_suite import load_model

CHECKPOINT = "/storage/users/ddofer/protsent_models/protsent_esmc_300m_v2/final"
PREFIX = "protsent_esmc_300m|scope|raw|"
SCOPE_DIGEST = SPLIT_DIGESTS["scope"]


def load_encoder(dtype=None):
    """Load the archived checkpoint, including from a relocated model directory."""
    archived = Path(CHECKPOINT)
    root = Path(os.environ.get("PROTSENT_MODEL_DIR", archived.parents[1]))
    encoder, _, _ = load_model(str(root / archived.parent.name / archived.name), device="cuda", torch_dtype=dtype)
    return encoder


@dataclass
class ResidueIndex:
    values: torch.Tensor
    offsets: np.ndarray  # Protein i occupies rows offsets[i]:offsets[i + 1].

    def rows(self):
        return self.values.split(np.diff(self.offsets).tolist())


def pack_residues(tokens):
    """Pack residue vectors once for repeated searches against the same gallery."""
    return ResidueIndex(torch.cat(tokens), np.cumsum([0] + [len(doc) for doc in tokens]))


@torch.inference_mode()
def encode_residues(sequences, dense, encoder=None, *, as_index=False, pooled_out=None):
    """Encode normalized residues and optionally write pooled vectors in input order."""
    if encoder is None:
        encoder = load_encoder()
    tokenizer, model = encoder
    model.eval()
    offsets = np.cumsum([0] + [min(len(seq), 1022) for seq in sequences])
    gallery = None
    pooled_cosines = []
    pooled_batches = []
    order = np.argsort([len(s) for s in sequences])
    for start in range(0, len(order), 16):
        batch = order[start:start + 16]
        # Preserve both boundary tokens within the archive's 1,024-token cap.
        seqs = [sequences[i][:1022] for i in batch]
        inputs = tokenizer(seqs, return_tensors="pt", padding=True,
                           truncation=True, max_length=1024)
        lengths = torch.tensor([len(seq) for seq in seqs])
        ids = inputs["input_ids"]
        columns = torch.arange(ids.shape[1])
        residue_mask = (columns > 0) & (columns <= lengths[:, None])
        assert torch.equal(inputs["attention_mask"].bool(), columns < lengths[:, None] + 2)
        assert (ids[:, 0] == 0).all() and (ids[torch.arange(len(batch)), lengths + 1] == 2).all()
        assert not torch.isin(ids[residue_mask], torch.tensor([0, 1, 2])).any()
        inputs = inputs.to("cuda")
        result = model(**inputs, return_dict=True)
        hidden = result.last_hidden_state
        if gallery is None:
            values = hidden.new_empty((int(offsets[-1]), hidden.shape[-1]), dtype=torch.float32)
            gallery = ResidueIndex(values, offsets)
            rows = gallery.rows()
        mask = inputs["attention_mask"].bool()
        pooled = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1)[:, None]
        if dense is not None:
            expected = torch.from_numpy(dense[batch]).to("cuda")
            pooled_cosines.append(F.cosine_similarity(pooled, expected))
        if pooled_out is not None:
            pooled_batches.append(pooled)
        for j, (index, seq) in enumerate(zip(batch, seqs)):
            F.normalize(hidden[j, 1:1 + len(seq)].float(), dim=1, out=rows[index])
    check = None
    if pooled_cosines:
        cosine = torch.cat(pooled_cosines).cpu().numpy()
        check = {"min": float(cosine.min()), "median": float(np.median(cosine))}
        if check["median"] < .99:
            raise RuntimeError(f"Re-encoded pooled vectors disagree: median cosine {check['median']}")
    if pooled_out is not None:
        pooled_out[order] = torch.cat(pooled_batches).cpu().numpy()
    return (gallery if as_index else rows), check


@torch.inference_mode()
def score_candidates(candidates, tokens, *, queries=None):
    """Score gallery IDs for each query. By default the gallery supplies the queries."""
    gallery = tokens if isinstance(tokens, ResidueIndex) else pack_residues(tokens)
    starts_cpu = gallery.offsets[candidates]
    candidate_lengths = gallery.offsets[candidates + 1] - starts_cpu
    device = gallery.values.device
    starts = torch.as_tensor(starts_cpu, device=device)
    last = torch.as_tensor(candidate_lengths - 1, device=device)
    columns = torch.arange(candidate_lengths.max(), device=device)
    out = torch.empty(candidates.shape, device=device, dtype=torch.float32)
    if queries is None:
        queries = gallery.rows()[:len(candidates)]
    if len(candidates) != len(queries):
        raise ValueError("Each query needs one row of candidate IDs")
    for q, width in enumerate(candidate_lengths.max(axis=1)):
        # Repeating the last document residue leaves its maximum unchanged.
        positions = starts[q, :, None] + torch.minimum(columns[:width], last[q, :, None])
        docs = gallery.values[positions].flatten(0, 1)
        query = queries[q].to(dtype=docs.dtype)
        similarities = (query @ docs.T).reshape(len(query), candidates.shape[1], width)
        out[q] = similarities.amax(2).sum(0, dtype=torch.float32)
    scores = out.cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite residue similarity")
    return scores


def rerank(ranking, tokens):
    result = ranking.copy()
    candidates = ranking[:, :30]
    order = np.argsort(-score_candidates(candidates, tokens), axis=1, kind="stable")
    result[:, :30] = np.take_along_axis(candidates, order, axis=1)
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
    tokens, pooled_check = encode_residues(sequences, dense, as_index=True)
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
