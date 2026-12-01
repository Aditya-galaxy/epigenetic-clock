"""Do different clocks agree about which people are ageing fast?

An intervention trial reports that a treatment slowed "the epigenetic clock". COSMOS reported an
effect on two of the five clocks it measured and not on the other three. One explanation is that
the clocks measure different biology and the treatment moved some of it. Another is that they
disagree about individuals in the first place, in which case which clock you chose did much of
the work.

This measures the second explanation directly. Age acceleration is the residual of predicted on
chronological age, which is the standard definition, and the question is how well two clocks agree
about who has a large one. Correlation answers it on average; the overlap between each clock's
top decile answers it for the people a trial would actually be powered on.
"""
import argparse
import json
import os
import pathlib
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _round import clean

CLOCKS = ["Horvathv1", "Hannum", "PhenoAge", "YingCausAge", "YingDamAge", "YingAdaptAge"]
CONVENTIONAL = {"Horvathv1", "Hannum", "PhenoAge"}
COHORTS = {"train": "GSE40279", "test": "GSE41169"}


def age_acceleration(df):
    slope, intercept = np.polyfit(df.age, df.predicted, 1)
    return df.predicted - (slope * df.age + intercept)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/clock_agreement.json")
    ap.add_argument("--decile", type=float, default=0.10)
    args = ap.parse_args()

    report = {}
    for cohort, accession in COHORTS.items():
        acc = {}
        for clock in CLOCKS:
            path = f"results/{clock}_{cohort}.csv"
            if not os.path.exists(path):
                sys.exit(f"missing {path}: run scripts/run_published_clocks.py first")
            acc[clock] = age_acceleration(pd.read_csv(path))
        A = pd.DataFrame(acc)
        n_top = max(5, round(len(A) * args.decile))
        top = {c: set(A[c].nlargest(n_top).index) for c in CLOCKS}

        pairs = []
        for a, b in combinations(CLOCKS, 2):
            shared = len(top[a] & top[b])
            pairs.append({
                "a": a, "b": b,
                "pearson_r": float(A[a].corr(A[b])),
                "spearman_r": float(A[a].corr(A[b], method="spearman")),
                "top_shared": shared,
                "top_n": n_top,
                "jaccard": shared / len(top[a] | top[b]),
                "both_conventional": a in CONVENTIONAL and b in CONVENTIONAL,
            })
        conv = [p for p in pairs if p["both_conventional"]]
        report[accession] = {
            "n": len(A),
            "pairs": pairs,
            "median_r_all": float(np.median([p["pearson_r"] for p in pairs])),
            "median_r_conventional": float(np.median([p["pearson_r"] for p in conv])),
            "median_jaccard_conventional": float(np.median([p["jaccard"] for p in conv])),
        }

        print(f"=== {accession}, n={len(A)}, top {n_top} by age acceleration ===")
        print(f"{'pair':32s} {'Pearson':>8s} {'Spearman':>9s} {'top overlap':>14s}")
        for p in pairs:
            mark = " *" if p["both_conventional"] else "  "
            print(f"{p['a']:14s} vs {p['b']:14s}{mark}{p['pearson_r']:+7.2f} "
                  f"{p['spearman_r']:+9.2f} {p['top_shared']:6d}/{n_top} "
                  f"(J={p['jaccard']:.2f})")
        print(f"  * both are conventional age-regressed clocks. Among those: "
              f"median r {report[accession]['median_r_conventional']:+.2f}, "
              f"median Jaccard {report[accession]['median_jaccard_conventional']:.2f}\n")

    os.makedirs("results", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(clean(report), fh, indent=2)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
