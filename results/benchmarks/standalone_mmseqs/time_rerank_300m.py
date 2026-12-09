"""Time 300M retrieval with the model and the SCOPe gallery resident on one GPU.

Pass --reference /path/to/rerank_c13ca52.py to time the original top-30 scorer.
All elapsed times include GPU synchronization. Gallery and single-query timings
exclude checkpoint loading. Online timings start at a raw sequence and end at
sorted target IDs on the host.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rerank_300m import (
    ARCHIVE,
    CHECKPOINT,
    SCOPE_DIGEST,
    ResidueIndex,
    encode_residues,
    load_encoder,
    per_query_metrics,
    rerank,
    score_candidates,
)


def timed(fn, *args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


@torch.inference_mode()
def single(sequence, self_id, encoder, pooled, residues, depth, transform):
    tokenizer, model = encoder
    inputs = tokenizer([sequence[:1022]], return_tensors="pt").to("cuda")
    hidden = model(**inputs, return_dict=True).last_hidden_state[0].float()
    cosine = pooled @ F.normalize(hidden.mean(0), dim=0)
    cosine[self_id] = -torch.inf
    ids = cosine.topk(depth).indices.cpu().numpy()
    query = F.normalize(hidden[1:-1], dim=1)
    if transform is not None:
        from residue_whitening import whiten_residues

        query = whiten_residues(query, *transform).to(residues.values.dtype)
    scores = score_candidates(ids[None, :], residues, queries=[query])[0]
    return ids[np.argsort(-scores, kind="stable")]


def time_online(seqs, encoder, pooled, cache, depth, transform):
    order = np.argsort([len(s) for s in seqs], kind="stable")
    varied = order[np.linspace(0, len(order) - 1, 101, dtype=int)]
    fixed = 1221   # Same 133-residue query as the indexed MMseqs2 timing.
    times = {}
    for label, sample in (("fixed_1221", [fixed] * 31), ("101_length_quantiles", varied)):
        single(seqs[sample[0]], sample[0], encoder, pooled, cache, depth, transform)
        ms = [1000 * timed(single, seqs[i], i, encoder, pooled, cache, depth, transform)[1] for i in sample]
        times[label] = {"n": len(ms), "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}
    return times


@torch.inference_mode()
def benchmark(args):
    meta = json.loads((args.embeddings / "inputs.json").read_text())
    seqs = meta["seqs"]["scope"]
    families = np.asarray(meta["labels"]["scope_family"])
    digest = hashlib.sha256(json.dumps(seqs, separators=(",", ":")).encode()).hexdigest()
    assert digest == SCOPE_DIGEST and len(seqs[1221]) == 133
    dense = np.load(args.embeddings / "protsent_esmc_300m/scope.npy")
    unit = dense / np.linalg.norm(dense, axis=1, keepdims=True)
    dense_gpu = torch.from_numpy(unit).cuda()
    similarities = unit @ unit.T
    np.fill_diagonal(similarities, -np.inf)
    ranking = np.argsort(-similarities, axis=1)[:, :-1]
    encoder, load_seconds = timed(load_encoder)
    encode_residues(seqs[:16], dense[:16], encoder)
    (cache, check), encode_seconds = timed(encode_residues, seqs, dense, encoder, as_index=True)
    report = {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32, "scope_sha256": digest,
        "queries": len(seqs), "residues": int(cache.offsets[-1]),
        "encoder_parameter_dtype": str(next(encoder[1].parameters()).dtype), "pooled_check": check,
        "checkpoint_load_seconds": load_seconds, "encode_gallery_seconds": encode_seconds,
        "pooled_gallery_bytes": dense_gpu.nbytes, "retrieval": {},
    }
    variants = [(None, "raw_fp32", cache)]
    if args.transform:
        from residue_whitening import load_transform, whiten_residues

        transform = load_transform(args.transform, checkpoint=CHECKPOINT, device="cuda")
        values = whiten_residues(cache.values, *transform).half()
        variants.append((transform, "whitened_fp16", ResidueIndex(values, cache.offsets)))
    for transform, name, index in variants:
        arms = report["retrieval"][name] = {"residue_gallery_bytes": index.values.nbytes}
        for depth in (10, 30):
            candidates = ranking[:, :depth]
            score_candidates(candidates[:32], index, queries=index.rows()[:32])
            runs = []
            for _ in range(3):
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                scores, dt = timed(score_candidates, candidates, index)
                runs.append(dt)
            peak = torch.cuda.max_memory_allocated() - before
            ordered = ranking.copy()
            ordered[:, :depth] = np.take_along_axis(candidates, np.argsort(-scores, kind="stable"), axis=1)
            m = per_query_metrics(ordered, families)
            arms[str(depth)] = {
                "warmed_shortlist_score_seconds": runs, "score_peak_extra_bytes": peak,
                "r1": m["hit1"][m["eligible"]].mean(), "map": m["ap"][m["eligible"]].mean(),
                "cached_single_query": time_online(seqs, encoder, dense_gpu, index, depth, transform),
            }
            if name == "raw_fp32" and depth == 30:
                raw_order = ordered[:, :30].copy()

    if args.reference:
        spec = importlib.util.spec_from_file_location("reference_rerank", args.reference)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        rows = cache.rows()
        ref.rerank(ranking[:32], rows)
        runs = []
        for _ in range(3):
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            ranked, dt = timed(ref.rerank, ranking, rows)
            runs.append(dt)
        peak = torch.cuda.max_memory_allocated() - before
        report["comparison_with_reference"] = {
            "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            "reference_rerank_seconds": runs,
            "optimized_rerank_seconds": [timed(rerank, ranking, cache)[1] for _ in range(3)],
            "reference_score_peak_extra_bytes": peak,
            "different_slots": int(np.count_nonzero(raw_order != ranked[:, :30])),
        }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", type=Path, default=ARCHIVE / "embeddings")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--transform", type=Path, help="Also measure full-width whitened FP16 retrieval.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.write_text(json.dumps(benchmark(args), indent=2, allow_nan=False) + "\n")
