"""Consolidate every benchmark arm into one normalised table.

The measured numbers live in ~90 files of three shapes -- per-arm suite CSVs,
bootstrap-CI JSONs, and alignment-baseline JSONs -- with names that encode the
run rather than the model. That is fine as an audit trail and unreadable as a
result. This emits one long-format CSV plus a Markdown view of it, so a reader
gets every model x probe x task in one place without opening any of them.

Reads only. Writes results/RESULTS.csv and results/RESULTS.md.

    uv run --no-sync python build_results_table.py [--selfcheck]
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap_ci import boot_ci

ROOT = Path(__file__).parent
BENCH = ROOT / "results" / "benchmarks"
ICLR = ROOT / "results" / "iclr_rebuttal"
MAXSIM = BENCH / "standalone_mmseqs"
MMSEQS = "MMseqs2 (-s 7.5)"
STRICT_ALIGNMENTS = {
    MMSEQS: ICLR / "mmseqs_scope" / "mmseqs_strict.npz",
    "HMMER (phmmer, filters off)": ICLR / "phmmer" / "phmmer_filters_off_strict.npz",
}
RETRIEVAL_METRICS = {"hit1": "R@1", "hit10": "R@10", "hit30": "R@30", "ap": "MAP"}

# Suite arms, as (display model, scale, results dir prefix). The directory names
# carry historical run names -- "protsent_old" is V1, "protsent_v3" is V2 -- so
# the mapping to paper names has to be explicit or the table lies.
ARMS = [
    ("ESM-2 35M", "35M", BENCH / "v3", "esm2_35m"),
    ("ProtSent-V1", "35M", BENCH / "v3", "protsent_old"),
    ("ProtSent-V2", "35M", BENCH / "v3", "protsent_v3"),
    ("ProtSent-V2.5", "35M", BENCH / "v3", "protsent_v2p5"),
    ("ProtSent-V2.5-noGOR", "35M", BENCH / "v3", "protsent_v2p5_nogor"),
    ("ESM-2 150M", "150M", BENCH / "v2_150m", "esm2_150m"),
    ("ProtSent-V1", "150M", BENCH / "v2_150m", "protsent_v1_150m"),
    ("ProtSent-V2", "150M", BENCH / "v2_150m", "protsent_v2_150m"),
    ("ProtSent-V2.5", "150M", BENCH / "v2_150m", "protsent_v2p5_150m"),
    ("ESM-C 300M", "300M", BENCH / "ism", "esmc_300m"),
    ("ISM-C 300M", "300M", BENCH / "ism", "ismc_300m"),
    ("ProtSent-ESMC-300M-V2", "300M", BENCH / "ism", "protsent_esmc_300m_v2"),
]

RETRIEVAL_TASK = "SCOPe-40 Structural Retrieval"
REMOTE_TASK = "SCOPe-40 Superfamily Retrieval (different family)"
CATH_TASK = "CATH-EAT Superfamily Transfer"
# Three tasks have an undefined one-vs-rest AUC because a test-split class is
# absent from train; published tallies cover the other 20 and report these
# separately (CLAUDE.md).
UNDEFINED_AUC = {
    "Antibiotic Resistance",
    "Remote Homology (Fold)",
    "Temperature Stability",
}
PRIMARY = ["AUC", "Spearman", "F1_Macro", "Accuracy"]
FALLBACK = ["Accuracy", "Spearman", "F1_Macro"]


def _load_arm(directory: Path, prefix: str, probe: str) -> pd.DataFrame | None:
    files = glob.glob(str(directory / f"{prefix}_{probe}" / "*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "Error" in df:
        df = df[df["Error"].isna()]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    # The suite appends and dedups keeping newest, so a rerun leaves stale rows.
    return df.sort_values("Date").drop_duplicates("Task", keep="last").set_index("Task")


def _primary_metric(row: pd.Series, task: str) -> tuple[str | None, float | None]:
    if task == RETRIEVAL_TASK:
        return "eligible_MAP", float(row["eligible_MAP"])
    for metric in FALLBACK if task in UNDEFINED_AUC else PRIMARY:
        if metric in row and pd.notna(row[metric]):
            return metric, float(row[metric])
    return None, None


def suite_rows() -> list[dict]:
    out: list[dict] = []
    for model, scale, directory, prefix in ARMS:
        for probe in ("knn", "linear"):
            df = _load_arm(directory, prefix, probe)
            if df is None:
                continue
            for task in df.index:
                metric, value = _primary_metric(df.loc[task], task)
                if metric is None:
                    continue
                out.append(
                    {
                        "model": model,
                        "scale": scale,
                        "probe": probe,
                        "task": task,
                        "metric": metric,
                        "value": round(value, 4),
                        "auc_undefined": task in UNDEFINED_AUC,
                    }
                )
    return out


def strict_alignment_scores(path: Path) -> dict[str, float]:
    """Family retrieval on eligible SCOPe queries, counting only returned hits."""
    with np.load(path) as scores:
        eligible = scores["eligible"]
        return {key: float(scores[key][eligible].mean()) for key in RETRIEVAL_METRICS}


def retrieval_rows() -> list[dict]:
    """SCOPe-40, eligible-query figures only.

    Unrestricted values are exactly eligible x 1693/2207 -- a query with no
    same-family protein in the gallery cannot succeed at any k -- so reporting
    both invites mixing them (CLAUDE.md).
    """
    out: list[dict] = []
    for model, scale, directory, prefix in ARMS:
        df = _load_arm(directory, prefix, "knn")  # retrieval ignores --probe_type
        if df is None or RETRIEVAL_TASK not in df.index:
            continue
        row = df.loc[RETRIEVAL_TASK]
        for col, name in (
            ("eligible_Recall@1", "R@1"),
            ("eligible_Recall@10", "R@10"),
            ("eligible_Recall@30", "R@30"),
            ("eligible_MAP", "MAP"),
        ):
            if col in row and pd.notna(row[col]):
                out.append(
                    {
                        "model": model,
                        "scale": scale,
                        "metric": name,
                        "value": round(float(row[col]), 4),
                        "source": "suite",
                    }
                )
    for model, path in STRICT_ALIGNMENTS.items():
        scores = strict_alignment_scores(path)
        for key, name in RETRIEVAL_METRICS.items():
            out.append(
                {
                    "model": model,
                    "scale": "n/a",
                    "metric": name,
                    "value": round(scores[key], 4),
                    "source": str(path.relative_to(ROOT / "results")),
                }
            )
    return out


def ci_rows() -> list[dict]:
    """Embedding comparisons from the suite. July alignment runs padded missing hits."""
    out: list[dict] = []
    for path in sorted(BENCH.glob("scope40_bootstrap_ci*.json")):
        data = json.loads(path.read_text())
        for comparison, metrics in data.get("paired", {}).items():
            if any(method in comparison for method in ("MMseqs2", "HMMER")):
                continue
            for metric, v in metrics.items():
                if not isinstance(v, dict) or "lo" not in v:
                    continue
                lo, hi = v["lo"], v["hi"]
                out.append(
                    {
                        "comparison": comparison,
                        "metric": metric,
                        # No silent 0.0 default: an unrecognised key would read
                        # as "no effect" rather than "not parsed".
                        "delta": round(v["mean"] if "mean" in v else v["delta"], 4),
                        "ci_lo": round(lo, 4),
                        "ci_hi": round(hi, 4),
                        "excludes_zero": bool(lo > 0 or hi < 0),
                        "source": path.name,
                    }
                )
    return out


def post_submission_rows() -> list[dict]:
    """Later reranking experiments, with the paper's pooled rows kept in retrieval_rows."""
    matched = json.loads((MAXSIM / "matched_300m.json").read_text())["means"]
    compact = json.loads((MAXSIM / "compact_maxsim.json").read_text())["metrics"]
    cath = json.loads((MAXSIM / "cath_rerank.json").read_text())
    mmseqs = json.loads((MAXSIM / "mmseqs_timing.json").read_text())["gpu"]["family"]
    rows = []
    for level, task in (("family", RETRIEVAL_TASK), ("other_family", REMOTE_TASK)):
        for key, metric in (("hit1", "R@1"), ("ap", "MAP")):
            for arm, label in (("esmc_300m", "Frozen ESM-C-300M"),
                               ("ismc_300m", "ISM-C-300M"),
                               ("protsent_esmc_300m", "ProtSent-ESMC-300M")):
                scores = matched[f"{level}|{arm}|own|white_fp16|{key}"]
                rows.append({"model": label + " + whitened MaxSim", "task": task,
                             "metric": metric, "value": scores, "source": "matched_300m.json"})
            for arm, label in (("pca128", "128D PCA MaxSim"), ("trained128", "128D trained MaxSim")):
                rows.append({"model": "ProtSent-ESMC-300M + " + label, "task": task,
                             "metric": metric, "value": compact[f"{level}|{key}"]["means"][arm],
                             "source": "compact_maxsim.json"})
            if level == "family":
                rows.append({"model": "Indexed GPU MMseqs2", "task": task, "metric": metric,
                             "value": mmseqs[key], "source": "mmseqs_timing.json", "scale": "n/a"})
    for arm, label in (("pooled_cosine", "pooled cosine"), ("white_fp16", "whitened MaxSim")):
        rows.append({"model": "ProtSent-ESMC-300M + " + label, "task": CATH_TASK, "metric": "Accuracy",
                     "value": cath["number_correct"][arm] / cath["n_queries"], "source": "cath_rerank.json"})
    for row in rows:
        row.setdefault("scale", "300M")
        row["source"] = f"benchmarks/standalone_mmseqs/{row['source']}"
    return rows


def strict_ci_rows() -> list[dict]:
    """Pair raw pooled ProtSent-V2 with each alignment method in ICLR query order."""
    rows = []
    with np.load(ICLR / "analysis" / "per_query.npz") as embeddings:
        for method, path in STRICT_ALIGNMENTS.items():
            with np.load(path) as alignment:
                eligible = alignment["eligible"]
                for scale in ("35M", "150M"):
                    prefix = f"protsent_{scale.lower()}|scope|raw|"
                    if not np.array_equal(eligible, embeddings[prefix + "eligible"]):
                        raise ValueError(f"Eligibility differs for {method} and ProtSent-V2 {scale}")
                    for key, metric in RETRIEVAL_METRICS.items():
                        model = embeddings[prefix + key][eligible]
                        baseline = alignment[key][eligible]
                        delta, lo, hi = boot_ci(model - baseline)
                        rows.append({"scale": scale, "alignment": method, "metric": metric,
                                     "ProtSent-V2": model.mean(), "alignment score": baseline.mean(),
                                     "delta": delta, "95% CI low": lo, "95% CI high": hi})
    return rows


def _md(df: pd.DataFrame, index_names: list[str]) -> str:
    """Markdown table from a frame. Local, so pandas' optional tabulate dep stays optional."""
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |",
            "|" + "|".join("---" if c in index_names else "---:" for c in cols) + "|"]
    for _, r in df.iterrows():
        cells = ["" if pd.isna(v) else (f"{v:.4f}" if isinstance(v, float) else str(v))
                 for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def render(suite: pd.DataFrame, retrieval: pd.DataFrame, cis: pd.DataFrame, post_submission: pd.DataFrame) -> str:
    lines = [
        "# ProtSent benchmark results",
        "",
        "Generated by `build_results_table.py`. Long-format data in `RESULTS.csv`.",
        "",
        "SCOPe-40 figures are eligible-query only (n=1,693 of 2,207). The 23-task",
        "suite reports its primary metric per task; the three tasks with an undefined",
        "one-vs-rest AUC are marked and excluded from published tallies.",
        "",
        "**No inferential claim follows from the 23-task aggregates below.** A sign",
        "test resolves almost none of the win/tie/loss records, so comparative",
        "adjectives over them are not supportable.",
        "",
        "The three 300M models share the ESM-C backbone. The 35M and 150M models use ESM-2.",
        "[Matched 300M comparison](benchmarks/ISM_COMPARISON.md#iclr-comparison-on-esm-c-300m)",
        "",
        "CATH / ProtTucker-EAT results are a separate protocol and live in",
        "`results/benchmarks/cath_eat/CATH_COMPARISON.md` and `CATH_LEVELS.md`.",
        "",
        "## SCOPe-40 retrieval",
        "",
        "Embedding scores come from the benchmark suite. The ICLR alignment runs",
        "count only hits returned by each tool. Every eligible",
        "query contributes to the mean, including queries without a hit.",
        "",
    ]
    piv = retrieval.pivot_table(
        index=["scale", "model"], columns="metric", values="value"
    ).reindex(columns=["R@1", "R@10", "R@30", "MAP"])
    lines += [_md(piv.round(4), ["scale", "model"]), ""]

    lines += ["## Post-submission 300M MaxSim benchmarks", "",
              "For SCOPe, the 300M checkpoints retrieve 30 candidates by pooled cosine and rerank with residue MaxSim.",
              "The 128D rows compare PCA and one trained projection on the same ProtSent shortlist.",
              "Remote SCOPe retrieval excludes same-family targets before choosing candidates.",
              "[Paired comparisons and replay commands](benchmarks/standalone_mmseqs/README.md)", ""]
    for task, title in ((RETRIEVAL_TASK, "SCOPe-40 family"),
                        (REMOTE_TASK, "SCOPe-40 superfamily outside the query's family"),
                        (CATH_TASK, "CATH-EAT superfamily")):
        rows = post_submission[post_submission.task == task]
        table = rows.pivot(index="model", columns="metric", values="value")
        table = table[["R@1", "MAP"]] if task != CATH_TASK else table
        lines += [f"### {title}", "", _md(table.round(4), ["model"]), ""]

    lines += ["## ICLR paired alignment comparisons", "",
              "The ICLR runs rescored pooled ProtSent-V2 on the same eligible queries as each",
              "alignment method. Each delta is ProtSent-V2 minus alignment. The 95% intervals",
              "use 10,000 paired bootstrap samples. [Model scores and phmmer comparisons](iclr_rebuttal/phmmer/paired.json)",
              "and [MMseqs2 scores by query](iclr_rebuttal/mmseqs_scope/mmseqs_strict.npz).", "",
              _md(pd.DataFrame(strict_ci_rows()).set_index("scale"), ["scale", "alignment", "metric"]), ""]

    if not cis.empty:
        lines += ["## Historical paired bootstrap comparisons between embeddings", "",
                  "The NeurIPS MMseqs2 intervals used rankings padded with unreturned targets and remain",
                  "in the [35M](benchmarks/scope40_bootstrap_ci.json) and",
                  "[150M](benchmarks/scope40_bootstrap_ci_150m.json) historical results.", "",
                  _md(cis.set_index("comparison"), ["comparison", "metric", "source"]), ""]

    # Iterate the scales the data actually has. A literal list here silently
    # dropped the 300M arms from the Markdown while leaving them in the CSV.
    for scale in sorted(suite.scale.unique(), key=lambda s: int(s.rstrip("M"))):
        for probe in ("knn", "linear"):
            sub = suite[(suite.scale == scale) & (suite.probe == probe)]
            if sub.empty:
                continue
            lines += [f"## {scale}, {probe} probe", ""]
            table = sub.pivot_table(index=["task", "metric"], columns="model", values="value")
            lines += [_md(table.round(4), ["task", "metric"]), ""]
    return "\n".join(lines)


def selfcheck() -> int:
    """Verify alignment rows against the independently saved run summaries."""
    retrieval = pd.DataFrame(retrieval_rows())
    for model, path in STRICT_ALIGNMENTS.items():
        summary = json.loads(path.with_name("summary.json").read_text())
        expected = summary.get("strict", summary)
        actual = retrieval[retrieval.model == model].set_index("metric").value.to_dict()
        assert actual == {name: round(expected[key], 4) for key, name in RETRIEVAL_METRICS.items()}
    suite = pd.DataFrame(suite_rows())
    assert not suite.empty, "no suite rows"
    assert suite.value.between(-1, 1).all(), "metric outside [-1, 1]"
    post_submission = pd.DataFrame(post_submission_rows())
    assert post_submission.value.between(0, 1).all()
    assert not post_submission.duplicated(["task", "model", "metric"]).any()
    with np.load(MAXSIM / "matched_300m_per_query.npz") as scores:
        for level, task in (("family", RETRIEVAL_TASK), ("other_family", REMOTE_TASK)):
            rows = post_submission[(post_submission.task == task)
                                   & (post_submission.model == "ProtSent-ESMC-300M + whitened MaxSim")]
            eligible = scores[f"{level}|eligible"]
            for key, metric in (("hit1", "R@1"), ("ap", "MAP")):
                expected = scores[f"{level}|protsent_esmc_300m|own|white_fp16|{key}"][eligible].mean()
                np.testing.assert_allclose(rows.loc[rows.metric == metric, "value"].item(), expected)
    print(f"selfcheck ok: {len(suite)} suite rows, {len(retrieval)} retrieval rows")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()

    suite = pd.DataFrame(suite_rows())
    retrieval = pd.DataFrame(retrieval_rows())
    cis = pd.DataFrame(ci_rows())
    post_submission = pd.DataFrame(post_submission_rows())
    markdown = render(suite, retrieval, cis, post_submission)

    out_csv = ROOT / "results" / "RESULTS.csv"
    long = pd.concat(
        [
            suite.assign(kind="suite"),
            retrieval.assign(kind="retrieval", probe="n/a", task=RETRIEVAL_TASK),
            post_submission.assign(kind="post_submission", probe="n/a"),
        ],
        ignore_index=True,
    )
    long.to_csv(out_csv, index=False)
    (ROOT / "results" / "RESULTS.md").write_text(markdown + "\n")
    print(f"wrote {out_csv} ({len(long)} rows) and results/RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
