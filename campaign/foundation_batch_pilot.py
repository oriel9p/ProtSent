"""Time two contrastive batch sizes from the same checkpoint and data cursor."""

import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from campaign.foundation_more_stage import checkpoint_state, patterns
from campaign.foundation_stage import read, write_json


def choose_global_pairs(root, resume, ranks):
    root, resume = Path(root), Path(resume)
    step = read(resume / "readouts.json")["step"]
    result = root / "more" / f"batch-choice-{ranks}.json"
    if result.is_file():
        previous = read(result)
        if previous["checkpoint"] == str(resume):
            return previous["global_pairs"]
    state = checkpoint_state(resume)
    layouts = {}
    for pairs in (672, 1344):
        cycles = 8064 // pairs
        with tempfile.TemporaryDirectory(prefix="protsent-batch-") as out:
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(ranks),
                "--module",
                "campaign.train_foundation",
                "--base-model",
                state["base_model"],
                "--arm",
                state["arm"],
                "--seed",
                str(state["seed"]),
                "--weight-in-batch-negatives",
                "--resume",
                str(resume),
                "--resize-pair-batch",
                "--pairs",
                *patterns(root, "pairs"),
                "--mlm",
                *patterns(root, "mlm"),
                "--output-dir",
                out,
                "--global-pairs",
                str(pairs),
                "--cached-minibatch",
                "48" if pairs // ranks > 96 else "0",
                "--mlm-tokens",
                str(min(229376, 32768 * ranks)),
                "--steps",
                str(step + cycles),
                "--log-every",
                "1",
                "--benchmark",
            ]
            env = {
                **os.environ,
                "NCCL_NVLS_ENABLE": "0",
                "OMP_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
            print(f"Timing {pairs} pairs on {ranks} GPUs", flush=True)
            proc = subprocess.run(
                cmd,
                env=env,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if proc.returncode:
            if pairs == 1344 and "out of memory" in proc.stdout.lower():
                layouts[str(pairs)] = {"result": "out_of_memory"}
                break
            raise RuntimeError(proc.stdout[-5000:])
        rows = [
            json.loads(line[line.index("{") :])
            for line in proc.stdout.splitlines()
            if '"event": "progress"' in line
        ]
        if len(rows) != cycles or rows[-1]["step"] != step + cycles:
            raise RuntimeError(f"Incomplete {pairs}-pair timing run")
        warm = rows[cycles // 3 :]
        layouts[str(pairs)] = {
            "pairs_per_second": pairs
            / statistics.mean(row["cycle_p50_seconds"] for row in warm),
            "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
            "timed_cycles": len(warm),
        }
    # Allow up to 5% throughput cost to double the negative pool.
    choice = (
        1344
        if layouts["1344"].get("pairs_per_second", 0)
        >= 0.95 * layouts["672"]["pairs_per_second"]
        else 672
    )
    write_json(
        result,
        {
            "checkpoint": str(resume),
            "ranks": ranks,
            "layouts": layouts,
            "global_pairs": choice,
        },
    )
    return choice
