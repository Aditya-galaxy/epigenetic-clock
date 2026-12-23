"""The GSE41169 group contrast on every clock in the primary wide set, not a subset.

scripts/clock_choice_flips.py runs this contrast on the narrow set in results/, which has no
DunedinPACE. The dimensionality analysis uses the seven clocks in ensemble_test.WIDE, so any text
that calls those seven the primary set has to report this contrast on all seven as well.

Differences are patients minus controls: positive means patients look older or age faster. Each
clock is tested on age acceleration, then again with estimated leukocyte proportions added to the
residualising regression. Units are years, except DunedinPACE, which is a pace (years per year).

Also written: Holm-adjusted p values across the seven, and the median pairwise correlation of the
same seven clocks' age acceleration in both cohorts.
"""
import argparse
import itertools
import json
import os
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from _round import clean
from ensemble_test import (
    COHORTS,
    TEST_MATRIX,
    WIDE,
    WIDE_DIR,
    WIDE_PLUS_GRIM,
    cell_proportions,
    groups,
    load,
)


def holm(pvals):
    """Holm step-down adjusted p values, in the input order."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    stepped = p[order] * (len(p) - np.arange(len(p)))
    out = np.empty(len(p))
    out[order] = np.minimum(1.0, np.maximum.accumulate(stepped))
    return out.tolist()


def contrast(acc, patient):
    """Welch test per clock, patients minus controls, with its 95% confidence interval."""
    rows = {}
    for clock in acc.columns:
        x = acc[clock].values
        res = stats.ttest_ind(x[patient], x[~patient], equal_var=False)
        ci = res.confidence_interval(0.95)
        rows[clock] = {"difference": float(x[patient].mean() - x[~patient].mean()),
                       "ci": [float(ci.low), float(ci.high)], "pval": float(res.pvalue)}
    for clock, p in zip(WIDE, holm([rows[c]["pval"] for c in WIDE]), strict=True):
        rows[clock]["pval_holm_seven"] = p
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/wide_group_contrast.json")
    args = ap.parse_args()

    grp = groups(TEST_MATRIX)
    # The series matrix codes diseasestatus as 1=control, 2=scz patient, and the label text
    # contains both words, so only the trailing code identifies a sample.
    code = grp.str.strip().str[-1]
    if set(code) != {"1", "2"}:
        sys.exit(f"unexpected diseasestatus codes: {sorted(set(code))}")
    patient = (code == "2").values

    report = {"direction": "patients minus controls",
              "n": {"patients": int(patient.sum()), "controls": int((~patient).sum())},
              "primary": WIDE, "sensitivity_only": [c for c in WIDE_PLUS_GRIM if c not in WIDE]}
    for name, cells in (("age_only", None), ("age_and_cells", cell_proportions("test"))):
        report[name] = contrast(load("test", WIDE_PLUS_GRIM, cells, WIDE_DIR), patient)
        print(f"\n{name}\n{'clock':13s} {'diff':>8s} {'95% CI':>18s} {'p':>8s} {'Holm':>7s}")
        for clock, r in report[name].items():
            h = r.get("pval_holm_seven")
            print(f"{clock:13s} {r['difference']:+8.3f} [{r['ci'][0]:+7.3f},{r['ci'][1]:+7.3f}] "
                  f"{r['pval']:8.4f} {'' if h is None else f'{h:7.4f}'}")

    report["median_pairwise_r"] = {}
    for cohort, accession in COHORTS.items():
        r = load(cohort, WIDE, None, WIDE_DIR).corr()
        report["median_pairwise_r"][accession] = float(
            np.median([r.loc[a, b] for a, b in itertools.combinations(WIDE, 2)]))
    print("\nmedian pairwise r, seven clocks:", report["median_pairwise_r"])

    with open(args.out, "w") as fh:
        json.dump(clean(report), fh, indent=2)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
