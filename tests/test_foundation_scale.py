import json

import pytest

from campaign import foundation_scale as scale

BULK, ANNEAL, BRIDGE = 62685, 62686, 62761


def stage(job_id, dependency="", size=2):
    return {
        "job_id": job_id,
        "job_state": ["PENDING"],
        "state_reason": "Dependency",
        "deadline": {"set": True, "infinite": False, "number": 1000},
        "dependency": dependency,
        "tres_per_node": f"gres/gpu:b300:{size}",
    }


@pytest.mark.parametrize(
    ("used", "current", "wanted"),
    [
        (8, 2, None),
        (2, 2, 7),
        (4, 7, 6),
        (6, 7, 4),
        (8, 7, 2),
    ],
)
def test_rebalance_verified_pending_stages(monkeypatch, used, current, wanted):
    jobs = {
        BULK: stage(BULK, f"afterok:62646_*,afterany:{BRIDGE}(unfulfilled)", current),
        ANNEAL: stage(ANNEAL, f"afterok:{BULK}(unfulfilled)", current),
        BRIDGE: {
            "job_state": ["RUNNING"],
            "nodes": "B300",
            "gres_detail": ["gpu:b300:2(IDX:2-3)"],
        },
    }
    node = {
        "state": ["MIXED"],
        "gres": "gpu:b300:8(S:0-1)",
        "gres_used": f"gpu:b300:{used}(IDX:0,2-7)",
        "gres_drained": "N/A",
    }
    changes = []
    monkeypatch.setattr(scale.time, "time", lambda: 999)
    monkeypatch.setattr(scale, "jobs_for", lambda names: jobs)
    monkeypatch.setattr(scale, "slurm", lambda *args: json.dumps({"nodes": [node]}))
    monkeypatch.setattr(
        scale, "resize", lambda job, name, size: changes.append((job["job_id"], size))
    )
    assert scale.poll(BULK, ANNEAL, BRIDGE)
    assert changes == ([] if wanted is None else [(BULK, wanted), (ANNEAL, wanted)])


def test_disappearance_and_start_races(monkeypatch):
    pending = stage(BULK)
    running = {**pending, "job_state": ["RUNNING"]}
    snapshots = iter([{}, {BULK: running}, {BULK: pending}, {BULK: running}])
    called = []

    def update(*args):
        called.append(args)
        raise RuntimeError("Job is no longer pending")

    monkeypatch.setattr(scale.time, "time", lambda: 999)
    monkeypatch.setattr(scale, "jobs_for", lambda names: next(snapshots))
    monkeypatch.setattr(scale, "slurm", update)
    for _ in range(3):
        scale.resize(pending, "ps-bulk", 6)
    assert called == [
        ("scontrol", "update", "JobId=62685", "TresPerNode=gres/gpu:b300:6")
    ]


def test_expired_and_unknown_jobs(monkeypatch):
    monkeypatch.setattr(scale.time, "time", lambda: 1000)
    assert not scale.pending(stage(BULK))

    def missing(*args):
        raise RuntimeError("slurm_load_jobs error: Invalid job id specified")

    monkeypatch.setattr(scale, "slurm", missing)
    assert scale.jobs_for({BULK: "ps-bulk"}) == {}
