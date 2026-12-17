"""Recompute paired SCOPe-40 contrasts from saved per-query scores on CPU."""

from pathlib import Path

import numpy as np

from campaign.foundation_compare import map_contrast

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2] / "iclr_rebuttal/analysis/per_query.npz"


def compare(name, groups, baseline, candidate):
    a, b = baseline.astype(float), candidate.astype(float)
    if a.shape != b.shape or a.shape != groups.shape or not np.isfinite([a, b]).all():
        raise ValueError(f"Invalid paired scores for {name}")
    delta, (lo, hi) = map_contrast(groups, a, b)
    print(
        f"{name:42s} {a.mean():.4f}  {b.mean():.4f}  {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    )


def main():
    # The ordered family codes follow the same archived gallery as the ICLR scores.
    with np.load(PAPER) as paper, np.load(HERE / "scope_ap.npz") as run:
        sf = np.array([".".join(x.split(".")[:3]) for x in run["families"]])
        use = run["family_eligible"]
        print("Paper checkpoints, family retrieval. Baseline is Pfam-whitened vanilla.")
        print(
            "Candidate and metric                        Base    Model   Difference [95% interval]"
        )
        for base, trained in (
            ("esm2_35m", "protsent_35m"),
            ("esm2_150m", "protsent_150m"),
            ("esmc_300m", "protsent_esmc_300m"),
        ):
            for method in ("raw", "full@pfam"):
                left = f"{base}|scope|full@pfam|"
                right = f"{trained}|scope|{method}|"
                for key in (left, right):
                    np.testing.assert_array_equal(paper[key + "eligible"], use)
                for score in ("ap", "hit1"):
                    compare(
                        f"{trained} {method} {score}",
                        sf[use],
                        paper[left + score][use],
                        paper[right + score][use],
                    )

        for task in ("family", "other_family"):
            groups = sf[run[task + "_eligible"]]
            print(
                f"\nDecember {task} MAP, {len(groups)} queries. Early = 1,600 and late = 18,967."
            )
            print(
                "Baseline to candidate                       Base    Model   Difference [95% interval]"
            )
            for mode in ("pooled", "white_fp16"):
                for base, trained in (
                    ("vanilla", "early"),
                    ("white", "early"),
                    ("white", "distilled"),
                    ("v2", "early_mean"),
                    ("late", "early"),
                ):
                    compare(
                        f"{mode} {base} to {trained}",
                        groups,
                        run[f"{task}_{base}_{mode}"],
                        run[f"{task}_{trained}_{mode}"],
                    )
            compare(
                "Early projection before and after MaxSim",
                groups,
                run[task + "_early_pooled"],
                run[task + "_early_white_fp16"],
            )


if __name__ == "__main__":
    main()
