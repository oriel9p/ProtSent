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


def budget(root):
    """Allocate the two context lengths from the actual filtered input sizes."""
    path = root / "exposure_budget.json"
    if path.is_file():
        return read(path)
    data = root / "data/train"
    pairs = pl.scan_parquet(str(data / "pairs-*.parquet"))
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
        pl.scan_parquet(str(data / "mlm-*.parquet"))
        .select(pl.col("length").cast(pl.UInt64).clip(upper_bound=510).sum())
        .collect()
        .item()
    )
    # A small remainder covers sequences that become identical after truncation
    # and incomplete globally distinct batches at the end of the streams.
    steps = int(0.98 * min(count, mlm_tokens * count / long) / GLOBAL_PAIRS)
    short_steps = int(0.8 * steps)
    if short_steps <= WARM_STAGE_END or steps <= short_steps:
        raise ValueError(
            f"Insufficient screened exposure for the planned stages: {steps} cycles"
        )
    spec = {
        "pair_rows": count,
        "short_pair_residues": short,
        "long_pair_residues": long,
        "available_mlm_residues_at_512": mlm_tokens,
        "global_pairs": GLOBAL_PAIRS,
        "bulk_end": short_steps,
        "anneal_end": steps,
    }
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as out:
        json.dump(spec, out, indent=2)
        out.write("\n")
    Path(out.name).replace(path)
    return spec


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
    else:
        plan = budget(root)
        previous = read(
            root / ("first-draw" if action == "bulk" else "bulk") / "status.json"
        )
        resume = previous["checkpoint"]
        pair_glob = train / "pairs-*.parquet"
        end = plan["bulk_end"] if action == "bulk" else plan["anneal_end"]
        if action == "annealed":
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
            229376,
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
