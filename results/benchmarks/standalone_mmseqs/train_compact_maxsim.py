"""Train a compact MaxSim head on frozen ProtSent-300M residue vectors."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from rerank_300m import (
    ARCHIVE,
    ResidueIndex,
    boot_ci,
    encode_residues,
    load_encoder,
    score_candidates,
)
from sentence_transformers.multi_vector_encoder.scoring import colbert_scores
from torch.nn.utils.rnn import pad_sequence
from whitening_300m import (
    average_precision_sum,
    gallery,
    pfam_exclusions,
    rank_cos,
    read_inputs,
    residue_transform,
)


def training_groups(sequences, index, source, rng):
    sample = pl.DataFrame({"sequence": [sequences[i] for i in index], "row": index})
    annotations = (
        pl.scan_parquet(source).select("sequence", "family_id", "clan_id")
        .join(sample.lazy(), on="sequence").unique().collect()
    )
    groups = defaultdict(lambda: defaultdict(list))
    for row, family, clan in sorted(annotations.select("row", "family_id", "clan_id").iter_rows()):
        groups[clan][family].append(row)
    selected = []
    for families in groups.values():
        if len(families) < 2:
            continue
        chosen = rng.choice(list(families), min(4, len(families)), replace=False)
        selected.append([rng.choice(families[f], min(2, len(families[f])), replace=False) for f in chosen])
    return selected


def loss_for_batch(head, bank, groups, rng):
    left, right = [], []
    for index in rng.choice(len(groups), 12, replace=False):
        families = groups[index]
        a, b = rng.choice(len(families), 2, replace=False)
        left.append(bank[int(rng.choice(families[a]))])
        right.append(bank[int(rng.choice(families[b]))])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q, d = (F.normalize(head(pad_sequence(rows, batch_first=True)), dim=-1) for rows in (left, right))
        qm = torch.arange(q.shape[1], device=q.device) < torch.tensor([len(x) for x in left], device=q.device)[:, None]
        dm = torch.arange(d.shape[1], device=d.device) < torch.tensor([len(x) for x in right], device=d.device)[:, None]
        score = colbert_scores(q, d[:, None], qm, dm[:, None], length_normalize=True)
    return F.cross_entropy(score * 40, torch.arange(len(left), device=q.device))


@torch.no_grad()
def evaluate(cache, rank, family, superfamily):
    keys = {}
    for task in ("family", "other_family"):
        ordered, relevant = gallery(rank, family, superfamily, task)
        top = relevant[:, :30]
        scores = score_candidates(ordered[:, :30], cache)
        new = np.take_along_axis(top, np.argsort(-scores, axis=1, kind="stable"), axis=1)
        eligible = relevant.any(axis=1)
        ap = average_precision_sum(relevant) + average_precision_sum(new) - average_precision_sum(top)
        keys[task] = {"hit1": new[eligible, 0].astype(float), "ap": ap[eligible] / relevant[eligible].sum(1)}
    return keys


def train(args):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    meta = read_inputs()
    sequences = meta["seqs"]["pfam_fit"]
    clean = np.setdiff1d(np.arange(len(sequences)), pfam_exclusions())
    fit, train_rows = clean[:3000], clean[3000:]
    train_rows = [int(i) for i in train_rows if 35 <= len(sequences[i]) <= 256]
    groups = training_groups(sequences, train_rows, args.pfam, rng)
    rows = sorted({int(i) for group in groups for f in group for i in f})
    folder = ARCHIVE / "embeddings/protsent_esmc_300m"
    pfam = np.load(folder / "pfam_fit.npy", mmap_mode="r")
    dense = np.load(folder / "scope.npy")
    encoder = load_encoder()
    fit_vectors, _ = encode_residues([sequences[i] for i in fit], pfam[fit], encoder)
    mean, projection = residue_transform(fit_vectors)
    del fit_vectors
    train_tokens, _ = encode_residues([sequences[i] for i in rows], pfam[rows], encoder)
    train_tokens = [((t - mean) @ projection).clone() for t in train_tokens]
    bank = dict(zip(rows, train_tokens))
    scope, _ = encode_residues(meta["seqs"]["scope"], dense, encoder, as_index=True)
    del encoder
    scope_values = (scope.values - mean) @ projection
    rank = rank_cos(dense)
    family = np.asarray(meta["labels"]["scope_family"])
    superfamily = np.asarray([".".join(f.split(".")[:3]) for f in family])
    initial = torch.eye(960, device="cuda")[-128:].contiguous()
    head = torch.nn.Linear(960, 128, bias=False, device="cuda")

    def score(values):
        cache = ResidueIndex(F.normalize(values, dim=1).half(), scope.offsets)
        return evaluate(cache, rank, family, superfamily)

    def fit_head(steps):
        head.load_state_dict({"weight": initial})
        optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=0)
        losses = []
        for _ in range(steps):
            optimizer.zero_grad()
            loss = loss_for_batch(head, bank, groups, rng)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if not np.isfinite(losses).all() or torch.equal(head.weight, initial):
            raise ValueError("Projection did not receive finite training updates")
        with torch.no_grad():
            return score(head(scope_values)), losses

    baseline = score(scope_values)
    compact = score(scope_values[:, -128:])
    fit_head(1)
    rng = np.random.default_rng(1)
    trained, losses = fit_head(args.steps)
    variants = {"full_width": baseline, "pca128": compact, "trained128": trained}
    stats = {}
    for task in baseline:
        for metric in baseline[task]:
            values = {name: scores[task][metric] for name, scores in variants.items()}
            stats[f"{task}|{metric}"] = {
                "means": {name: float(row.mean()) for name, row in values.items()},
                "trained_minus_pca": boot_ci(values["trained128"] - values["pca128"]),
                "trained_minus_full": boot_ci(values["trained128"] - values["full_width"]),
            }
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"steps": args.steps, "clans": len(groups), "domains": len(rows), "metrics": stats,
              "loss_first_20": float(np.mean(losses[:20])), "loss_last_20": float(np.mean(losses[-20:]))}
    (args.out / "compact_maxsim.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    torch.save({"mean": mean.cpu(), "projection": (projection @ head.weight.detach().T).cpu()},
               args.out / "compact_maxsim.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pfam", type=Path, default=Path("/storage/users/ddofer/data/pfam_sorted.parquet"))
    parser.add_argument("--steps", type=int, default=400)
    train(parser.parse_args())
