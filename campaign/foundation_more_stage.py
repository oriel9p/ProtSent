"""Continue the original bulk checkpoint on screened data in a separate run."""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import polars as pl
import torch

from campaign.foundation_dev import checkpoint_digest
from campaign.foundation_stage import (
    CAMPAIGN,
    latest_checkpoint,
    launch,
    read,
    write_json,
)
from campaign.train_foundation import files_for, manifest, ordered_manifest

TRAIN_END = datetime(2026, 12, 13, 2, tzinfo=ZoneInfo("Asia/Jerusalem")).timestamp()
SAVE_SECONDS = 300
RESIDUES = 510
OUT_OF_MEMORY = re.compile(r"OutOfMemoryError|CUDA[^\n]*out of memory", re.IGNORECASE)
CONTROLLED_STOPS = {"time_or_signal", "pairs_exhausted", "mlm_exhausted", "step_limit"}


def cutoff():
    stop_at = os.environ.get("PROTSENT_TRAIN_UNTIL")
    campaign_end = datetime.fromisoformat(stop_at).timestamp() if stop_at else TRAIN_END
    allocation_end = os.environ.get("SLURM_JOB_END_TIME")
    return min(campaign_end, int(allocation_end)) if allocation_end else campaign_end


def patterns(root, stream):
    return [
        str(root / path / f"{stream}-*.parquet")
        for path in ("data/train", "more/data/train")
    ]


def checkpoint_state(path):
    return torch.load(
        path / "trainer_state.pt", map_location="meta", mmap=True, weights_only=True
    )


def remaining_supply(root, state):
    """Count unread rows under the checkpoint's ordered manifest and pending queues."""
    pair_paths, mlm_paths = (
        [
            entry[0]
            for entry in ordered_manifest(
                manifest(files_for(patterns(root, name))), state[key]
            )
        ]
        for name, key in (("pairs", "pair_manifest"), ("mlm", "mlm_manifest"))
    )
    pair_rows, pair_residues = (
        pl.scan_parquet(pair_paths)
        .slice(state["pair_offset"])
        .select(
            pl.len().alias("rows"),
            sum(
                pl.col(c).str.len_bytes().clip(upper_bound=RESIDUES).cast(pl.UInt64)
                for c in ("sequence_a", "sequence_b")
            )
            .sum()
            .alias("residues"),
        )
        .collect(engine="streaming")
        .row(0)
    )
    pair_rows += len(state["pair_pending"])
    pair_residues += sum(
        min(len(a), RESIDUES) + min(len(b), RESIDUES)
        for a, b, *_ in state["pair_pending"]
    )
    mlm_residues = (
        pl.scan_parquet(mlm_paths)
        .slice(state["mlm_offset"])
        .select(pl.col("length").clip(upper_bound=RESIDUES).cast(pl.UInt64).sum())
        .collect(engine="streaming")
        .item()
    ) + sum(min(len(sequence), RESIDUES) for sequence, _ in state["mlm_pending"])
    return pair_rows, pair_residues, mlm_residues


def plan_run(
    origin, state, ranks, global_pairs, supply, seconds, pairs_per_second=None
):
    rows, pair_residues, mlm_residues = supply
    if not rows or not pair_residues or not mlm_residues or seconds <= 0:
        return None
    pair_mean = pair_residues / rows
    data_cycles = rows // global_pairs
    if data_cycles < 1:
        return None
    # Use throughput to place the cosine tail. Only data and the wall-clock guard stop training.
    if not pairs_per_second:
        pairs_per_second = 672 / max(2.0, 10.0 / ranks)
    schedule_cycles = min(
        data_cycles,
        max(
            1,
            int(
                min(mlm_residues / pair_mean, seconds * pairs_per_second) / global_pairs
            ),
        ),
    )
    extra_residues = round(schedule_cycles * global_pairs * pair_mean)
    return {
        "origin": str(origin),
        "origin_step": state["step"],
        "arm": state["arm"],
        "base_model": state["base_model"],
        "seed": state["seed"],
        "origin_global_pairs": state["global_pairs"],
        "global_pairs": global_pairs,
        "target_step": state["step"] + data_cycles,
        "schedule_tokens": min(state["pair_tokens"], state["mlm_tokens"])
        + extra_residues,
        "decay_tokens": max(1, round(0.15 * extra_residues)),
        "ready_pair_rows": rows,
        "ready_pair_residues": pair_residues,
        "ready_mlm_residues": mlm_residues,
        "planning_ranks": ranks,
        "schedule_cycles_estimate": schedule_cycles,
        "schedule_pairs_per_second": pairs_per_second,
    }


def source_checkpoint(root, source):
    if source is not None:
        origin = (root / source).resolve()
    else:
        status = read(root / "bulk/status.json")
        if status["reason"] != "step_limit":
            raise ValueError(
                "Default continuation requires the completed original bulk stage"
            )
        origin = (root / status["checkpoint"]).resolve()
    if (root / "more").resolve() in origin.parents:
        raise ValueError("The continuation source must be an original checkpoint")
    if read(origin / "readouts.json")["max_tokens"] != 512:
        raise ValueError("Use an original 512-token checkpoint before annealing")
    return origin


def publish_latest(output, origin, origin_step, reason):
    latest = latest_checkpoint(output)
    checkpoint = latest[1] if latest else origin
    data = read(checkpoint / "readouts.json")
    result = {
        "checkpoint": str(checkpoint),
        "origin": str(origin),
        "step": data["step"],
        "advanced_cycles": data["step"] - origin_step,
        "pair_tokens": data["pair_tokens"],
        "mlm_tokens": data["mlm_tokens"],
        "reason": reason,
    }
    write_json(output / "latest.json", result)
    return result


def evaluate_latest(root):
    output = root / "more"
    pointer = output / "latest.json"
    if (output / "plan.json").is_file():
        plan = read(output / "plan.json")
        latest = latest_checkpoint(output)
        if not pointer.is_file() or (
            latest and read(pointer)["checkpoint"] != str(latest[1])
        ):
            publish_latest(
                output,
                Path(plan["origin"]),
                plan["origin_step"],
                "last_committed_checkpoint",
            )
    saved = read(pointer)
    if not saved["advanced_cycles"]:
        raise SystemExit("Continuation saved no new checkpoint to evaluate.")
    checkpoint = Path(saved["checkpoint"]).resolve()
    relative = str(checkpoint.relative_to(output.resolve()))
    selection = {
        "checkpoint": relative,
        "checkpoint_relative": relative,
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "step": saved["step"],
    }
    locked = output / "selected.json"
    if not locked.is_file():
        with TemporaryDirectory(prefix=".selection-", dir=output) as temp:
            candidate = Path(temp) / "selected.json"
            write_json(candidate, selection)
            try:
                os.link(candidate, locked)
            except FileExistsError:
                pass
    if read(locked) != selection:
        raise ValueError(f"Continuation selection is already locked at {locked}")
    launch(
        [
            "/bin/bash",
            CAMPAIGN / "foundation_dev.sbatch",
            "--model",
            saved["checkpoint"],
            "--name",
            Path(saved["checkpoint"]).name,
            "--output-dir",
            output / "dev_eval",
            "--afdb",
            root / "data/dev/pairs-dev.parquet",
        ]
    )


def training_command(root, plan, resume, ranks, attempt, seconds):
    pairs = plan["global_pairs"]
    cached = (48 if pairs // ranks > 96 else 0, 32, 16)[attempt]
    options = ["--cached-minibatch", cached] if cached else []
    if resume == Path(plan["origin"]) and pairs != plan["origin_global_pairs"]:
        options.append("--resize-pair-batch")
    return [
        "/bin/bash",
        CAMPAIGN / "foundation_train.sbatch",
        root / "more",
        "--base-model",
        plan["base_model"],
        "--arm",
        plan["arm"],
        "--resume",
        resume,
        "--pairs",
        *patterns(root, "pairs"),
        "--mlm",
        *patterns(root, "mlm"),
        "--global-pairs",
        pairs,
        "--seed",
        plan["seed"],
        "--mlm-tokens",
        min(229376, ranks * (32768 >> attempt)),
        "--steps",
        plan["target_step"],
        "--hours",
        seconds / 3600,
        "--decay-tokens",
        plan["decay_tokens"],
        "--schedule-tokens",
        plan["schedule_tokens"],
        "--log-every",
        25,
        "--save-every",
        500,
        "--weight-in-batch-negatives",
        *options,
    ]


def run_training(command, touched_stop):
    oom = False
    command = list(map(str, command))
    print("Starting", command, flush=True)
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            oom |= bool(OUT_OF_MEMORY.search(line))
            touched_stop()
        return child.wait(), oom


def continue_training(root, source, ranks):
    if ranks < 2 or ranks > 7 or 672 % ranks:
        raise ValueError("Use a 2-, 3-, 4-, 6-, or 7-GPU allocation")
    output = root / "more"
    output.mkdir(exist_ok=True)
    plan_path = output / "plan.json"
    status = output / "status.json"
    stop = False

    def mark_stop():
        if stop:
            (output / ".stop").touch()

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        mark_stop()

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if plan_path.is_file():
        plan = read(plan_path)
        origin = Path(plan["origin"])
        if source is not None and (root / source).resolve() != origin:
            raise ValueError("Continuation already has a different original checkpoint")
    else:
        origin = source_checkpoint(root, source)
        state = checkpoint_state(origin)
        publish_latest(output, origin, state["step"], "waiting_for_training")
        seconds = cutoff() - time.time() - SAVE_SECONDS
        supply = (
            remaining_supply(root, state) if seconds > 0 and not stop else (0, 0, 0)
        )
        pilot = plan_run(origin, state, ranks, 672, supply, seconds)
        if not pilot:
            publish_latest(output, origin, state["step"], "no_training_budget")
            return 0
        from campaign.foundation_batch_pilot import choose_global_pairs

        pairs = choose_global_pairs(root, origin, ranks)
        if pairs not in (672, 1344):
            raise ValueError(f"Unexpected batch pilot result: {pairs}")
        receipt = output / f"batch-choice-{ranks}.json"
        measured = read(receipt) if receipt.is_file() else {}
        speeds = (
            measured.get("layouts", {})
            if measured.get("checkpoint") == str(origin)
            else {}
        )
        seconds = cutoff() - time.time() - SAVE_SECONDS
        plan = plan_run(
            origin,
            state,
            ranks,
            pairs,
            supply,
            seconds,
            speeds.get(str(pairs), {}).get("pairs_per_second"),
        )
        if not plan and pairs != 672:
            plan = plan_run(
                origin,
                state,
                ranks,
                672,
                supply,
                seconds,
                speeds.get("672", {}).get("pairs_per_second"),
            )
        if not plan or stop:
            publish_latest(output, origin, state["step"], "no_training_budget")
            return 0
        write_json(plan_path, plan)

    for attempt in range(3):
        newest = latest_checkpoint(output)
        step, resume = newest or (plan["origin_step"], origin)
        seconds = cutoff() - time.time() - SAVE_SECONDS
        if stop or seconds <= 0 or step >= plan["target_step"]:
            reason = "step_limit" if step >= plan["target_step"] else "time_or_signal"
            publish_latest(output, origin, plan["origin_step"], reason)
            return 0
        previous_status = status.stat().st_mtime_ns if status.is_file() else None
        code, oom = run_training(
            training_command(root, plan, resume, ranks, attempt, seconds), mark_stop
        )
        stopped = (
            read(status)
            if status.is_file() and status.stat().st_mtime_ns != previous_status
            else {}
        )
        oom = oom and code != 0
        reason = (
            "out_of_memory"
            if oom
            else stopped.get("reason", "time_or_signal" if stop else "training_failure")
        )
        saved = publish_latest(output, origin, plan["origin_step"], reason)
        if code == 0 or reason in CONTROLLED_STOPS or stop:
            return 0
        if not oom:
            return code
        if attempt == 2:
            return 0 if saved["advanced_cycles"] else code
    raise AssertionError("Training attempt loop terminated unexpectedly")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--source", type=Path, help="Override the original completed bulk checkpoint"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run cached development probes on the last usable checkpoint",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    if args.eval:
        evaluate_latest(root)
    else:
        raise SystemExit(
            continue_training(root, args.source, int(os.environ["SLURM_GPUS_ON_NODE"]))
        )


if __name__ == "__main__":
    main()
