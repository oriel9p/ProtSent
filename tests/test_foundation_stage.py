import json
import sys

import polars as pl

from campaign import foundation_stage as stage


def checkpoint(root, stage_name, step, *, complete=True):
    path = root / stage_name / f"checkpoint-{step:08d}"
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(b"fixture")
    (path / "readouts.json").write_text(
        json.dumps(
            {"step": step, "pair_tokens": step * 200, "mlm_tokens": step * 200},
        )
    )
    if complete:
        (path / "trainer_state.pt").write_bytes(b"fixture")
    return path


def invoke(monkeypatch, root, action, ranks):
    commands = []
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", str(ranks))
    monkeypatch.setattr(sys, "argv", [str(stage.__file__), action, str(root)])
    monkeypatch.setattr(stage, "launch", commands.append)
    stage.main()
    return commands


def test_bridge_uses_ready_exposure_without_freezing_final_budget(
    tmp_path, monkeypatch
):
    data = tmp_path / "data/train"
    data.mkdir(parents=True)
    pl.DataFrame(
        {"sequence_a": ["ACDEFGHIK"] * 3000, "sequence_b": ["LMNPQRSTV"] * 3000}
    ).write_parquet(data / "pairs-000.parquet")
    pl.DataFrame({"length": [31] * 3000}).write_parquet(data / "mlm-000.parquet")
    stage.write_json(tmp_path / "decision.json", {"winner": "projected"})
    checkpoint(tmp_path, "first-draw", 1)
    bridge = checkpoint(tmp_path, "bulk-bridge", 2)
    checkpoint(tmp_path, "bulk-bridge", 3, complete=False)

    [args] = invoke(monkeypatch, tmp_path, "bulk-bridge", 2)
    assert args[2] == tmp_path / "bulk-bridge"
    assert args[args.index("--resume") + 1] == bridge
    assert args[args.index("--steps") + 1] == int(0.8 * int(0.98 * 3000 / 672))
    assert args[args.index("--mlm-tokens") + 1] == 65536
    assert args[args.index("--cached-minibatch") + 1] == 48
    assert not (tmp_path / "exposure_budget.json").exists()

    (tmp_path / "bulk-bridge/checkpoint-00000003/trainer_state.pt").write_bytes(
        b"fixture"
    )
    assert invoke(monkeypatch, tmp_path, "bulk-bridge", 2) == []
    assert not (tmp_path / "exposure_budget.json").exists()


def test_bulk_resumes_committed_bridge_and_skips_a_completed_target(
    tmp_path, monkeypatch
):
    stage.write_json(tmp_path / "decision.json", {"winner": "projected"})
    checkpoint(tmp_path, "first-draw", 1600)
    bridge = checkpoint(tmp_path, "bulk-bridge", 2000)
    stage.write_json(
        tmp_path / "exposure_budget.json", {"bulk_end": 2500, "anneal_end": 3000}
    )
    [args] = invoke(monkeypatch, tmp_path, "bulk", 7)
    assert args[2] == tmp_path / "bulk"
    assert args[args.index("--resume") + 1] == bridge
    assert args[args.index("--steps") + 1] == 2500
    assert args[args.index("--global-pairs") + 1] == 672
    assert args[args.index("--mlm-tokens") + 1] == 229376
    assert "--cached-minibatch" not in args

    done = checkpoint(tmp_path, "bulk", 2500)
    assert invoke(monkeypatch, tmp_path, "bulk", 7) == []
    assert stage.read(tmp_path / "bulk/status.json")["checkpoint"] == str(done)
    assert invoke(monkeypatch, tmp_path, "bulk-bridge", 2) == []


def test_anneal_resumes_with_the_original_schedule_and_reuses_completed_target(
    tmp_path, monkeypatch
):
    stage.write_json(tmp_path / "decision.json", {"winner": "projected"})
    bulk = checkpoint(tmp_path, "bulk", 2500)
    stage.write_json(
        tmp_path / "bulk/status.json",
        {**stage.read(bulk / "readouts.json"), "checkpoint": str(bulk)},
    )
    stage.write_json(
        tmp_path / "exposure_budget.json",
        {
            "bulk_end": 2500,
            "anneal_end": 3000,
            "pair_rows": 3000,
            "long_pair_residues": 1_000_000,
        },
    )
    [first] = invoke(monkeypatch, tmp_path, "annealed", 7)
    resume_index = first.index("--resume") + 1
    assert first[resume_index] == str(bulk)
    assert first[first.index("--steps") + 1] == 3000
    assert first[first.index("--decay-tokens") + 1] == 112_000_000
    assert first[first.index("--schedule-tokens") + 1] == 112_500_000

    partial = checkpoint(tmp_path, "annealed", 2700)
    checkpoint(tmp_path, "annealed", 2900, complete=False)
    [resumed] = invoke(monkeypatch, tmp_path, "annealed", 7)
    first[resume_index] = partial
    assert resumed == first

    finished = checkpoint(tmp_path, "annealed", 3000)
    status_path = tmp_path / "annealed/status.json"
    stage.write_json(status_path, {"reason": "running", "step": 2700})
    assert invoke(monkeypatch, tmp_path, "annealed", 7) == []
    status = stage.read(status_path)
    assert status == {
        **stage.read(finished / "readouts.json"),
        "reason": "step_limit",
        "advanced_steps": 0,
        "checkpoint": str(finished),
    }
    assert invoke(monkeypatch, tmp_path, "annealed", 7) == []
    assert stage.read(status_path) == status
