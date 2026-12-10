"""Adjust pending ProtSent stages to fit the B300 GPUs available to them."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

STAGE = Path(__file__).with_name("foundation_stage.sbatch").resolve()
REQUESTS = {f"gres/gpu:b300:{count}": count for count in (7, 6, 4, 2)}
WAIT_REASONS = {"Dependency", "Priority", "Resources", "None"}


def slurm(*args):
    result = subprocess.run(
        args, capture_output=True, text=True, timeout=20, check=False
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip().partition("\n")[0])
    return result.stdout


def jobs_for(names):
    try:
        raw = slurm("squeue", "--jobs=" + ",".join(map(str, names)), "--json")
    except RuntimeError as exc:
        if str(exc) == "slurm_load_jobs error: Invalid job id specified":
            return {}
        raise
    jobs = {}
    for job in json.loads(raw)["jobs"]:
        job_id = job["job_id"]
        if (job["user_id"], job["name"], job["partition"]) != (
            os.getuid(),
            names[job_id],
            "low",
        ) or Path(job["command"]).resolve() != STAGE:
            raise ValueError(f"Unexpected identity for Slurm job {job_id}")
        jobs[job_id] = job
    return jobs


def pending(job):
    if not job or job["job_state"] != ["PENDING"]:
        return False
    deadline = job["deadline"]
    return (
        deadline["set"]
        and not deadline["infinite"]
        and time.time() < deadline["number"]
    )


def waits_for(job, predecessor_id):
    dependency = job["dependency"] if job else ""
    return "?" not in dependency and any(
        re.fullmatch(rf"after(?:any|ok):{predecessor_id}(?:\([^)]*\))?", part)
        for part in dependency.split(",")
    )


def gpu_count(gres):
    return sum(
        map(int, re.findall(r"(?:^|,)gpu:b300:(\d+)(?:\([^)]*\))?(?=,|$)", gres))
    )


def gpu_request(node, predecessor):
    if not set(node["state"]) <= {"IDLE", "MIXED", "ALLOCATED", "COMPLETING"}:
        return 2
    used = gpu_count(node["gres_used"])
    available = gpu_count(node["gres"]) - gpu_count(node["gres_drained"]) - used
    if (
        predecessor
        and predecessor["nodes"] == "B300"
        and predecessor["job_state"] in (["RUNNING"], ["COMPLETING"])
    ):
        available += min(used, sum(map(gpu_count, predecessor["gres_detail"])))
    return next((size for size in REQUESTS.values() if size <= available), 2)


def updateable(job):
    return (
        pending(job)
        and job["state_reason"] in WAIT_REASONS
        and job["tres_per_node"] in REQUESTS
    )


def resize(job, name, wanted):
    job_id = job["job_id"]
    current = jobs_for({job_id: name}).get(job_id)
    if (
        not updateable(current)
        or current["tres_per_node"] != job["tres_per_node"]
        or current["dependency"] != job["dependency"]
    ):
        return
    # The controller rejects this TRES change if the job starts during the RPC.
    try:
        slurm(
            "scontrol",
            "update",
            f"JobId={job_id}",
            f"TresPerNode=gres/gpu:b300:{wanted}",
        )
    except RuntimeError:
        if pending(jobs_for({job_id: name}).get(job_id)):
            raise
        return
    print(f"Requested {wanted} B300 GPUs for pending job {job_id}", flush=True)


def poll(bulk_id, anneal_id, bridge_id):
    names = {bulk_id: "ps-bulk", anneal_id: "ps-annealed", bridge_id: "ps-bulk-bridge"}
    jobs = jobs_for(names)
    bulk, anneal, bridge = (jobs.get(job_id) for job_id in names)
    if not (pending(bulk) or pending(anneal)):
        return False
    [node] = json.loads(slurm("scontrol", "show", "node", "B300", "--json"))["nodes"]
    before_bulk = bridge if waits_for(bulk, bridge_id) else None
    before_anneal = (
        (before_bulk if pending(bulk) else bulk) if waits_for(anneal, bulk_id) else None
    )
    for job, predecessor in ((bulk, before_bulk), (anneal, before_anneal)):
        if updateable(job):
            wanted = gpu_request(node, predecessor)
            if REQUESTS[job["tres_per_node"]] != wanted:
                resize(job, names[job["job_id"]], wanted)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bulk", "anneal", "bridge"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--continuation", type=int)
    args = parser.parse_args()
    stages = (args.bulk, args.anneal, args.bridge)
    if args.continuation and any(stages):
        parser.error("Pass the continuation or the three original stages")
    if not args.continuation and (not all(stages) or len(set(stages)) != 3):
        parser.error("Pass distinct bulk, anneal, and bridge job IDs")

    failures = 0
    while True:
        try:
            if args.continuation:
                name = "ps-more-train"
                job = jobs_for({args.continuation: name}).get(args.continuation)
                active = pending(job)
                if updateable(job):
                    [node] = json.loads(
                        slurm("scontrol", "show", "node", "B300", "--json")
                    )["nodes"]
                    wanted = gpu_request(node, None)
                    if REQUESTS[job["tres_per_node"]] != wanted:
                        resize(job, name, wanted)
            else:
                active = poll(*stages)
            if not active:
                print(
                    "No pending training stages before the campaign deadline",
                    flush=True,
                )
                return
        except (KeyError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            failures += 1
            print(f"Slurm poll failed ({failures}/3): {exc}", flush=True)
            if failures == 3:
                raise SystemExit(1) from exc
        else:
            failures = 0
        time.sleep(60)


if __name__ == "__main__":
    main()
