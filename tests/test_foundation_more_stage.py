import sys
from types import SimpleNamespace

import polars as pl
import pytest
import torch
import transformers

if not hasattr(transformers, "EsmcForMaskedLM"):
    pytest.skip("The campaign uses its native ESM-C runtime", allow_module_level=True)

from campaign import foundation_more_stage as more


def checkpoint(root, step, state=None):
    path = root / f"checkpoint-{step:08d}"
    path.mkdir(parents=True)
    (path / "model.safetensors").touch()
    torch.save(state or {}, path / "trainer_state.pt")
    more.write_json(
        path / "readouts.json",
        {
            "step": step,
            "max_tokens": 512,
            "pair_tokens": step * 300_000,
            "mlm_tokens": step * 300_000,
        },
    )
    return path


def fixture_inputs(root):
    original = root / "data/train"
    additional = root / "more/data/train"
    for folder in (original, additional):
        folder.mkdir(parents=True)
    pairs = original / "pairs-000.parquet"
    mlm = original / "mlm-000.parquet"
    pl.DataFrame(
        {"sequence_a": ["A" * 10] * 3000, "sequence_b": ["C" * 20] * 3000}
    ).write_parquet(pairs)
    pl.DataFrame(
        {"sequence_a": ["A" * 40] * 8000, "sequence_b": ["C" * 80] * 8000}
    ).write_parquet(additional / "pairs-more-000.parquet")
    pl.DataFrame({"length": [50] * 25_000}).write_parquet(mlm)
    pl.DataFrame({"length": [30] * 10_000}).write_parquet(
        additional / "mlm-032.parquet"
    )
    state = {
        "step": 500,
        "seed": 42,
        "arm": "projected",
        "base_model": "base",
        "global_pairs": 672,
        "pair_tokens": 150_000_000,
        "mlm_tokens": 150_000_000,
        "pair_manifest": more.manifest([str(pairs)]),
        "mlm_manifest": more.manifest([str(mlm)]),
        "pair_offset": 1000,
        "mlm_offset": 5000,
        "pair_pending": [("A" * 80, "C" * 30, "group", "pair")],
        "mlm_pending": [("T" * 100, "mlm")],
    }
    origin = checkpoint(root / "bulk", 500, state)
    more.write_json(
        root / "bulk/status.json", {"reason": "step_limit", "checkpoint": str(origin)}
    )
    return origin, state


def test_restart_keeps_optimizer_cursor_and_exports_controlled_checkpoint(
    tmp_path, monkeypatch
):
    origin, state = fixture_inputs(tmp_path)
    assert more.remaining_supply(tmp_path, state) == (10001, 1_020_110, 1_300_100)
    plans = []
    pilot_calls = []

    def choose(root, resume, ranks):
        pilot_calls.append((root, resume, ranks))
        more.write_json(
            root / "more/batch-choice-2.json",
            {"checkpoint": str(resume), "layouts": {"1344": {"pairs_per_second": 1}}},
        )
        return 1344

    def fake_training(command, mark_stop):
        plans.append(command)
        step = 500 + len(plans)
        saved = checkpoint(tmp_path / "more", step)
        if len(plans) == 1:
            return 1, True
        more.write_json(
            tmp_path / "more/status.json",
            {
                "reason": "time_or_signal",
                "step": step,
                "checkpoint": str(saved),
            },
        )
        return 1, False

    monkeypatch.setitem(
        sys.modules,
        "campaign.foundation_batch_pilot",
        SimpleNamespace(choose_global_pairs=choose),
    )
    monkeypatch.setattr(more.signal, "signal", lambda *args: None)
    monkeypatch.setattr(more.time, "time", lambda: 1000)
    monkeypatch.setattr(more, "TRAIN_END", 100_000)
    monkeypatch.setenv("SLURM_JOB_END_TIME", "7000")
    monkeypatch.setattr(more, "run_training", fake_training)

    assert more.continue_training(tmp_path, None, 2) == 0
    assert pilot_calls == [(tmp_path, origin, 2)]

    def value(command, option):
        return command[command.index(option) + 1]

    first, retry = plans
    assert value(first, "--resume") == origin
    assert value(retry, "--resume") == tmp_path / "more/checkpoint-00000501"
    assert "--resize-pair-batch" in first and "--resize-pair-batch" not in retry
    assert (
        "--weight-in-batch-negatives" in first
        and "--weight-in-batch-negatives" in retry
    )
    assert value(first, "--global-pairs") == value(retry, "--global-pairs") == 1344
    assert value(first, "--steps") == value(retry, "--steps") == 507
    assert more.read(tmp_path / "more/plan.json")["schedule_cycles_estimate"] == 4
    assert value(first, "--schedule-tokens") == value(retry, "--schedule-tokens")
    assert value(first, "--decay-tokens") == value(retry, "--decay-tokens")
    assert value(first, "--hours") == (7000 - 1000 - 300) / 3600
    assert value(first, "--cached-minibatch") == 48
    assert value(retry, "--cached-minibatch") == 32
    latest = more.read(tmp_path / "more/latest.json")
    assert (latest["step"], latest["advanced_cycles"], latest["reason"]) == (
        502,
        2,
        "time_or_signal",
    )

    checkpoint(tmp_path / "more", 503)
    evaluations = []
    monkeypatch.setattr(more, "launch", evaluations.append)
    more.evaluate_latest(tmp_path)
    [eval_command] = evaluations
    assert value(eval_command, "--model") == str(tmp_path / "more/checkpoint-00000503")
    assert (
        more.read(tmp_path / "more/latest.json")["reason"]
        == "last_committed_checkpoint"
    )
    lock = tmp_path / "more/selected.json"
    assert more.read(lock) == {
        "checkpoint": "checkpoint-00000503",
        "checkpoint_relative": "checkpoint-00000503",
        "checkpoint_sha256": more.checkpoint_digest(
            tmp_path / "more/checkpoint-00000503"
        ),
        "step": 503,
    }
    chosen = lock.read_bytes()
    checkpoint(tmp_path / "more", 504)
    with pytest.raises(ValueError, match="already locked"):
        more.evaluate_latest(tmp_path)
    assert lock.read_bytes() == chosen


def test_oom_retries_are_bounded_and_publish_original_fallback(tmp_path, monkeypatch):
    origin, state = fixture_inputs(tmp_path)
    output = tmp_path / "more"
    more.write_json(
        output / "plan.json",
        more.plan_run(origin, state, 2, 672, (5000, 500_000, 600_000), 7200),
    )
    monkeypatch.setattr(more.signal, "signal", lambda *args: None)
    monkeypatch.setattr(more.time, "time", lambda: 1000)
    attempts = []

    def fail(command, mark_stop):
        attempts.append(command)
        return 1, True

    monkeypatch.setattr(more, "run_training", fail)
    assert more.continue_training(tmp_path, None, 2) == 1
    assert len(attempts) == 3
    latest = more.read(output / "latest.json")
    assert latest["checkpoint"] == str(origin)
    assert latest["advanced_cycles"] == 0 and latest["reason"] == "out_of_memory"
    monkeypatch.setattr(
        more, "launch", lambda command: pytest.fail("Scored the fallback")
    )
    with pytest.raises(SystemExit, match="no new checkpoint"):
        more.evaluate_latest(tmp_path)
