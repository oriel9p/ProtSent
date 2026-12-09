"""Time SCOPe searches on a prepared MMseqs2 target. Run from the full ICLR worktree."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from iclr_rebuttal.mmseqs_scope_strict import strict_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Keep the GPU target resident with gpuserver.")
    args = parser.parse_args()
    mmseqs = os.getenv("MMSEQS") or shutil.which("mmseqs") or "/storage/users/ddofer/software/mmseqs/bin/mmseqs"
    threads = os.getenv("SLURM_CPUS_PER_TASK", str(len(os.sched_getaffinity(0))))
    archive = Path("results/iclr_rebuttal")
    meta = json.loads((archive / "embeddings/inputs.json").read_text())
    seqs = meta["seqs"]["scope"]
    digest = hashlib.sha256(json.dumps(seqs, separators=(",", ":")).encode()).hexdigest()
    if digest != "7d06c3eea9c4e0df9d1bae8fab1515d83ddb0bdce9ca689952a62475d6e7d1aa":
        raise ValueError("SCOPe sequence order differs from the archived input")
    family = np.asarray(meta["labels"]["scope_family"])
    eligible = np.load(archive / "mmseqs_scope/mmseqs_strict.npz")["eligible"]
    mid = int(np.argsort([len(s) for s in seqs], kind="stable")[len(seqs) // 2])
    report = {"binary": subprocess.check_output([mmseqs, "version"], text=True).strip(),
              "threads": int(threads), "host": os.uname().nodename, "gpu_server": args.gpu,
              "single_query_id": mid, "single_query_residues": len(seqs[mid]), "sequences": len(seqs)}
    if args.gpu:
        report["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)

        def run(*cmd):
            start = time.perf_counter()
            subprocess.run([mmseqs, *cmd, "-v", "0"], cwd=folder, check=True, stdout=subprocess.DEVNULL)
            return time.perf_counter() - start

        for name, records in (("all", enumerate(seqs)), ("one", [(mid, seqs[mid])])):
            (folder / f"{name}.fa").write_text("".join(f">{i}\n{s}\n" for i, s in records))
            report[f"{name}_createdb_s"] = run("createdb", f"{name}.fa", name)
        target = "all"
        index_options = ["-s", "7.5"]
        search_options = ["-s", "7.5"]
        if args.gpu:
            target = "padded"
            report["pad_s"] = run("makepaddedseqdb", "all", target, "--threads", threads)
            index_options = ["--index-subset", "2"]
            search_options = ["--gpu", "1", "--gpu-server", "1", "--gpu-server-wait-timeout", "20",
                              "--prefilter-mode", "1"]
        report["index_s"] = run("createindex", target, "index_tmp", "--threads", threads, *index_options)
        server = None
        try:
            if args.gpu:
                server = subprocess.Popen([mmseqs, "gpuserver", target, "--max-seqs", "300",
                                           "--prefilter-mode", "1", "--db-load-mode", "2"],
                                          cwd=folder, stdout=subprocess.DEVNULL)
            for query in ("one", "all"):
                times, exports = [], []
                for rep in range(4):
                    out = f"{query}_{rep}"
                    times.append(run("search", query, target, out, out + "_tmp", "--threads", threads,
                                     "--db-load-mode", "2", "--max-seqs", "300", "-e", "10", *search_options))
                    exports.append(run("convertalis", query, target, out, out + ".tsv", "--threads", threads,
                                       "--format-output", "query,target,evalue,bits"))
                report[query] = {"search_s_after_warmup": times[1:], "tsv_s_after_warmup": exports[1:]}
            hits = {}
            for row in (folder / (out + ".tsv")).read_text().splitlines():
                q, t, e, b = row.split()
                if q != t:
                    hits.setdefault(int(q), []).append((float(e), -float(b), int(t)))
            ranks = {q: list(dict.fromkeys(t for _, _, t in sorted(row))) for q, row in hits.items()}
            scores = strict_metrics(ranks, family)
            np.testing.assert_array_equal(eligible, scores["eligible"])
            report["family"] = {k: float(scores[k][eligible].mean()) for k in ("hit1", "ap")}
            report["per_query"] = {k: scores[k].tolist() for k in ("hit1", "ap")}
            if not args.gpu:
                with np.load(archive / "mmseqs_scope/mmseqs_strict.npz") as reference:
                    for k in ("hit1", "ap"):
                        np.testing.assert_allclose(scores[k], reference[k], atol=1e-12)
        finally:
            if server is not None:
                server.terminate()
                server.wait(timeout=15)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
