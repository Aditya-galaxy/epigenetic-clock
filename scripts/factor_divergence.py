"""How far does a combined clock score move when composition is handled before the factor?

Voloshchuk et al. (PLoS One 2026) build a combined epigenetic age score by residualising each
clock on chronological age, running a one-factor analysis on those residuals, and entering
leukocyte proportions later as covariates in the regressions that use the score. The result in
this repository's dimensionality section is that composition is what breaks the single-factor
structure, which implies the factor itself carries composition. If so, adjusting downstream
cannot undo it.

That is an argument about method. This script turns it into a number: build the score both ways
on the same people and ask how far the two disagree.

  Score A, their order    clocks residualised on chronological age, then one-factor analysis
  Score B, adjusted first clocks residualised on chronological age AND estimated cell
                          proportions, then the same one-factor analysis

Both use principal-axis factoring with Bartlett scores, implemented here rather than imported so
the method is visible and adds no dependency. Bartlett is the scoring method the Cebu analysis
used.

The clock set is not theirs. They used Horvath, Hannum, PhenoAge, GrimAge, DNAmTL and
DunedinPACE; this repository holds Horvath, Hannum, PhenoAge, CausAge, DamAge and AdaptAge. The
question here is where the adjustment enters, not whether their numbers reproduce, and that
difference is a limitation rather than a detail.

What would make the comparison uninteresting: scores correlating at close to 1 with almost nobody
changing rank. That outcome is worth finding cheaply, and the script reports it plainly either
way.
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from _round import clean

PRIMARY = ["Horvathv1", "Hannum", "PhenoAge", "YingCausAge"]
ALL_SIX = PRIMARY + ["YingDamAge", "YingAdaptAge"]
COHORTS = {"train": "GSE40279", "test": "GSE41169"}
SEED = 20261203


def residualise(df, cells=None):
    """Residual of predicted on chronological age, and optionally on cell proportions too.

    Proportions sum to one, so one column is dropped to keep the design matrix non-singular.
    """
    X = np.column_stack([np.ones(len(df)), df.age.values])
    if cells is not None:
        X = np.column_stack([X, cells.values[:, :-1]])
    beta, *_ = np.linalg.lstsq(X, df.predicted.values, rcond=None)
    return df.predicted.values - X @ beta


def principal_axis(R, n_iter=200, tol=1e-9):
    """One-factor principal-axis factoring. Returns loadings and uniquenesses.

    Communalities start at the squared multiple correlation of each variable with the rest, the
    conventional prior, and are iterated to convergence.
    """
    Rinv = np.linalg.pinv(R)
    h2 = 1.0 - 1.0 / np.clip(np.diag(Rinv), 1e-9, None)      # squared multiple correlations
    load = None
    for _ in range(n_iter):
        Rr = R.copy()
        np.fill_diagonal(Rr, h2)
        w, v = np.linalg.eigh(Rr)
        i = int(np.argmax(w))
        lam = v[:, i] * np.sqrt(max(w[i], 1e-12))
        if lam.sum() < 0:
            lam = -lam
        new = lam ** 2
        if np.max(np.abs(new - h2)) < tol:
            h2 = new
            load = lam
            break
        h2 = np.clip(new, 1e-6, 0.999)
        load = lam
    psi = np.clip(1.0 - load ** 2, 1e-6, None)
    return load, psi


def bartlett_scores(Z, load, psi):
    """Bartlett factor scores: f = (L' Psi^-1 L)^-1 L' Psi^-1 z."""
    Pi = np.diag(1.0 / psi)
    A = load @ Pi @ load
    return (Z @ Pi @ load) / A


def score(frame, clocks):
    Z = (frame[clocks] - frame[clocks].mean()) / frame[clocks].std(ddof=1)
    R = np.corrcoef(Z.values.T)
    load, psi = principal_axis(R)
    return bartlett_scores(Z.values, load, psi), load


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="results/factor_divergence.json")
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    report = {}

    for setname, clocks in [("primary_four", PRIMARY), ("all_six", ALL_SIX)]:
        report[setname] = {"clocks": clocks}
        for cohort, acc in COHORTS.items():
            cp = f"results/cell_proportions_{cohort}.csv"
            if not os.path.exists(cp):
                sys.exit(f"missing {cp}: run scripts/estimate_cell_composition.py first")
            cells = pd.read_csv(cp, index_col=0).reset_index(drop=True)
            a_cols, b_cols = {}, {}
            for c in clocks:
                d = pd.read_csv(f"results/{c}_{cohort}.csv")
                a_cols[c] = residualise(d)
                b_cols[c] = residualise(d, cells)
            A = pd.DataFrame(a_cols)
            B = pd.DataFrame(b_cols)
            fa, load_a = score(A, clocks)
            fb, load_b = score(B, clocks)
            # Scores are defined up to sign; align before comparing.
            if np.corrcoef(fa, fb)[0, 1] < 0:
                fb = -fb
            za = (fa - fa.mean()) / fa.std(ddof=1)
            zb = (fb - fb.mean()) / fb.std(ddof=1)
            r = float(np.corrcoef(za, zb)[0, 1])
            rho = float(pd.Series(za).corr(pd.Series(zb), method="spearman"))
            qa = pd.qcut(za, 5, labels=False, duplicates="drop")
            qb = pd.qcut(zb, 5, labels=False, duplicates="drop")
            moved = float((qa != qb).mean())
            da = pd.qcut(za, 10, labels=False, duplicates="drop")
            db = pd.qcut(zb, 10, labels=False, duplicates="drop")
            top_a = set(np.where(da == 9)[0])
            top_b = set(np.where(db == 9)[0])
            jac = len(top_a & top_b) / len(top_a | top_b) if (top_a | top_b) else float("nan")
            boot = []
            n = len(za)
            for _ in range(args.boot):
                idx = rng.integers(0, n, n)
                boot.append(np.corrcoef(za[idx], zb[idx])[0, 1])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            report[setname][acc] = {
                "n": int(n), "pearson_r": r, "spearman_r": rho,
                "r_boot_ci": [float(lo), float(hi)],
                "mean_abs_z_shift": float(np.mean(np.abs(za - zb))),
                "max_abs_z_shift": float(np.max(np.abs(za - zb))),
                "fraction_changing_quintile": moved,
                "top_decile_jaccard": float(jac),
                "loadings_age_only": dict(zip(clocks, load_a.tolist(), strict=True)),
                "loadings_cell_adjusted": dict(zip(clocks, load_b.tolist(), strict=True)),
            }

    print(f"{'set':14s} {'cohort':10s} {'n':>5s} {'r':>7s} {'95% CI':>16s} "
          f"{'quintile moves':>15s} {'top-decile J':>13s}")
    for setname in report:
        for acc in COHORTS.values():
            v = report[setname][acc]
            ci = f"[{v['r_boot_ci'][0]:.3f}, {v['r_boot_ci'][1]:.3f}]"
            print(f"{setname:14s} {acc:10s} {v['n']:5d} {v['pearson_r']:7.3f} {ci:>16s} "
                  f"{v['fraction_changing_quintile']:>14.0%} {v['top_decile_jaccard']:>13.2f}")
    with open(args.out, "w") as fh:
        json.dump(clean(report), fh, indent=2)
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
