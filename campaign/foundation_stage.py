"""Continue the selected ESM-C run and evaluate its checkpoints under Slurm."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import polars as pl

CAMPAIGN = Path(__file__).resolve().parent
GLOBAL_PAIRS = 672
WARM_STAGE_END = 1600
REVISION = "9f21f03f410cff40d1e189d622364f1c2df59eef"


def read(path):
    return json.loads(path.read_text())


def ready_exposure(root):
    """Count only published shards without freezing the final training budget."""
    data = root / "data/train"
    pair_files = sorted(data.glob("pairs-*.parquet"))
    mlm_files = sorted(data.glob("mlm-*.parquet"))
    if not pair_files or not mlm_files:
        return {"bulk_end": 0, "anneal_end": 0}
    pairs = pl.scan_parquet(pair_files)
    sides = [
        pl.col(col).str.len_bytes().cast(pl.UInt64)
        for col in ("sequence_a", "sequence_b")
    ]
    count, short, long = (
        pairs.select(
            pl.len().alias("rows"),
            sum(s.clip(upper_bound=510) for s in sides).sum().alias("short"),
            sum(s.clip(upper_bound=1022) for s in sides).sum().alias("long"),
        )
        .collect()
        .row(0)
    )
    mlm_tokens = (
        pl.scan_parquet(mlm_files)
        .select(pl.col("length").cast(pl.UInt64).clip(upper_bound=510).sum())
        .collect()
        .item()
    )
    # A small remainder covers sequences that become identical after truncation
    # and incomplete globally distinct batches at the end of the streams.
    steps = (
        int(0.98 * min(count, mlm_tokens * count / long) / GLOBAL_PAIRS) if long else 0
    )
    return {
        "pair_rows": count,
        "short_pair_residues": short,
        "long_pair_residues": long,
        "available_mlm_residues_at_512": mlm_tokens,
        "global_pairs": GLOBAL_PAIRS,
        "bulk_end": int(0.8 * steps),
        "anneal_end": steps,
    }


def write_json(path, spec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(spec, out, indent=2)
        out.write("\n")
    Path(out.name).replace(path)


def budget(root):
    """Allocate the two context lengths after the full preparation dependency."""
    path = root / "exposure_budget.json"
    if path.is_file():
        return read(path)
    spec = ready_exposure(root)
    if spec["bulk_end"] <= WARM_STAGE_END or spec["anneal_end"] <= spec["bulk_end"]:
        raise ValueError(
            f"Insufficient screened exposure for the planned stages: {spec['anneal_end']} cycles"
        )
    write_json(path, spec)
    return spec


def latest_checkpoint(*directories):
    ready = []
    for directory in directories:
        for path in directory.glob("checkpoint-*"):
            suffix = path.name.removeprefix("checkpoint-")
            if suffix.isdecimal() and all(
                (path / name).is_file()
                for name in ("readouts.json", "model.safetensors", "trainer_state.pt")
            ):
                ready.append((int(suffix), path))
    return max(ready, default=None)


def finish_if_complete(directory, checkpoint, step, target, *, publish_status=True):
    if step < target:
        return False
    print(
        f"{directory.name} has no additional work at cycle {step} (target {target}).",
        flush=True,
    )
    if publish_status:
        readouts = read(Path(checkpoint) / "readouts.json")
        status = {
            "reason": "step_limit",
            "step": step,
            "pair_tokens": readouts["pair_tokens"],
            "mlm_tokens": readouts["mlm_tokens"],
            "checkpoint": str(checkpoint),
        }
        path = directory / "status.json"
        previous = read(path) if path.is_file() else {}
        if any(previous.get(key) != value for key, value in status.items()):
            write_json(path, {**status, "advanced_steps": 0})
    return True


def launch(command):
    command = list(map(str, command))
    print("Starting", command, flush=True)
    os.execv(command[0], command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "select-arm",
            "first-draw",
            "bulk-bridge",
            "bulk",
            "annealed",
            "eval",
            "select-final",
        ),
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", nargs="?", choices=("first-draw", "bulk", "annealed"))
    parser.add_argument(
        "--through", type=int, help="First-draw cycle to save while new shards arrive"
    )
    args = parser.parse_args()
    root, action = args.root.resolve(), args.action
    if args.through is not None and (
        action != "first-draw" or not 144 < args.through <= WARM_STAGE_END
    ):
        parser.error(
            f"--through requires first-draw and a cycle in (144, {WARM_STAGE_END}]"
        )
    dev = root / "dev_eval"
    decision = root / "decision.json"
    if action == "select-arm":
        launch(
            [
                sys.executable,
                CAMPAIGN / "foundation_compare.py",
                "--direct",
                dev / "direct-144",
                "--projected",
                dev / "projected-144",
                "--direct-log",
                *sorted((root / "logs").glob("direct-*.out")),
                "--projected-log",
                *sorted((root / "logs").glob("projected-*.out")),
                "--output",
                decision,
            ]
        )
    winner = read(decision)
    if action == "select-final":
        launch(
            [
                sys.executable,
                CAMPAIGN / "foundation_compare.py",
                "--stages",
                dev / (winner["winner"] + "-144"),
                dev / "first-draw",
                dev / "bulk",
                dev / "annealed",
                "--vanilla",
                dev / "vanilla-esmc300",
                "--archived",
                dev / "archived-protsent300",
                "--output",
                root / "selected.json",
            ]
        )
    if action == "eval":
        if args.stage is None:
            parser.error("eval requires a stage")
        saved = read(root / args.stage / "status.json")
        launch(
            [
                "/bin/bash",
                CAMPAIGN / "foundation_dev.sbatch",
                "--model",
                saved["checkpoint"],
                "--name",
                args.stage,
                "--output-dir",
                dev,
                "--afdb",
                root / "data/dev/pairs-dev.parquet",
            ]
        )

    train = root / "data/train"
    base = (
        Path(os.environ.get("HF_HOME", "/storage/models/hf_home"))
        / "hub/models--biohub--ESMC-300M/snapshots"
        / REVISION
    )
    options = []
    if action == "first-draw":
        checkpoints = sorted((root / action).glob("checkpoint-[0-9]*"))
        resume = checkpoints[-1] if checkpoints else winner["checkpoint"]
        end = args.through or WARM_STAGE_END
        pair_glob = train / "pairs-[0-9]*.parquet"
    elif action in {"bulk-bridge", "bulk"}:
        bridge = action == "bulk-bridge"
        if bridge and latest_checkpoint(root / "bulk"):
            print(
                "Bulk training has already advanced. Skipping the bridge.", flush=True
            )
            return
        previous = latest_checkpoint(
            root / "first-draw", root / "bulk-bridge", root / "bulk"
        )
        if previous is None:
            raise FileNotFoundError("No committed first-draw checkpoint")
        step, resume = previous
        end = (ready_exposure(root) if bridge else budget(root))["bulk_end"]
        if finish_if_complete(
            root / action, resume, step, end, publish_status=not bridge
        ):
            return
        pair_glob = train / "pairs-*.parquet"
    else:
        plan = budget(root)
        previous = read(root / "bulk/status.json")
        end = plan["anneal_end"]
        step, resume = latest_checkpoint(root / action) or (
            previous["step"],
            previous["checkpoint"],
        )
        if finish_if_complete(root / action, resume, step, end):
            return
        pair_glob = train / "pairs-*.parquet"
        duration = round(
            (end - previous["step"])
            * GLOBAL_PAIRS
            * plan["long_pair_residues"]
            / plan["pair_rows"]
        )
        options = [
            "--max-tokens",
            1024,
            "--cached-minibatch",
            48,
            "--decay-tokens",
            duration,
            "--schedule-tokens",
            previous["pair_tokens"] + duration,
        ]
    ranks = int(os.environ.get("SLURM_GPUS_ON_NODE", "7"))
    if action != "annealed" and GLOBAL_PAIRS // ranks > 96:
        options += ["--cached-minibatch", 48]
    launch(
        [
            "/bin/bash",
            CAMPAIGN / "foundation_train.sbatch",
            root / action,
            "--base-model",
            base,
            "--arm",
            winner["winner"],
            "--resume",
            resume,
            "--pairs",
            pair_glob,
            "--mlm",
            train / "mlm-*.parquet",
            "--global-pairs",
            GLOBAL_PAIRS,
            "--mlm-tokens",
            min(229376, 32768 * ranks),
            "--steps",
            end,
            "--log-every",
            25,
            "--save-every",
            1000,
            *options,
        ]
    )


if __name__ == "__main__":
    main()
