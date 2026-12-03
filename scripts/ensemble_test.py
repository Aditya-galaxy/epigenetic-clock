"""Are the clocks noisy measures of one process, or measures of different things?

This is the discriminating question behind Figure 1b of Belsky and Ryan (Nat Med 2026): an
intervention can move a clock through aging biology, or through other biology that the clock also
responds to. The two worlds make opposite predictions about the clocks' joint structure.

  ONE PROCESS, MEASURED NOISILY. Age acceleration from each clock is a common latent factor plus
  independent error. Then the correlation matrix is rank one plus a diagonal, a single component
  dominates, the loading pattern replicates across cohorts, and averaging clocks cancels error so
  an ensemble beats the typical single clock on any external contrast.

  DIFFERENT BIOLOGY. No single factor reproduces the correlations, more than one component
  survives, loadings do not replicate, and averaging mixes signals rather than cancelling noise.

Four tests, none of which requires new data.

  1. Dimensionality, by parallel analysis. The number of components whose eigenvalue exceeds the
     95th percentile of eigenvalues from random data of identical shape. Comparing against random
     data rather than against 1.0 avoids the Kaiser rule, which over-extracts.
  2. Unidimensionality, by vanishing tetrads. If one factor generates four indicators then
     r_ij*r_kl = r_ik*r_jl = r_il*r_jk. Each tetrad difference is bootstrapped; a difference whose
     interval excludes zero is a violation. This tests the rank-one structure directly rather than
     reading it off a scree plot.
  3. Replication of the loading pattern across the two cohorts, by Tucker's congruence
     coefficient. A real factor loads the same way in a second sample.
  4. The ensemble's behaviour on the one external contrast available, 33 controls against 56
     schizophrenia patients in GSE41169. Under one-process-plus-noise the mean-z ensemble should
     show a larger standardised effect than the typical single clock.

WHICH CLOCKS. The primary set is the clocks that each claim to estimate biological age:
Horvath, Hannum, PhenoAge and CausAge. DamAge and AdaptAge are excluded from the primary test
and reported separately, because Ying et al. built them to separate damaging from adaptive
change and they correlate at about -0.6 by construction. Including them would reject
unidimensionality for a reason that is designed in rather than discovered, which would look like
a finding and would not be one. This choice is made here, before the result is seen, for the
same reason the rest of this work pre-specifies things.
"""
import argparse
import hashlib
import itertools
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy import stats

# The repository root and the scripts directory must be importable before the local imports
# below, because this file is run as scripts/ensemble_test.py rather than as a package module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from _round import clean

from src.data import read_metadata

PRIMARY = ["Horvathv1", "Hannum", "PhenoAge", "YingCausAge"]
BY_DESIGN_OPPOSED = ["YingDamAge", "YingAdaptAge"]
# Eight clocks, produced by scripts/run_more_clocks.py. A one-factor model over four indicators
# is just-identified: two degrees of freedom and three tetrad differences, which is the sharpest
# test available at that width and not a powerful one. Eight gives twenty degrees of freedom and
# seventy quadruples, so rank one is genuinely at risk of rejection rather than barely testable.
WIDE = ["Horvathv1", "Horvathv2", "Hannum", "Lin",
        "PhenoAge", "GrimAgeV2", "DunedinPACE", "YingCausAge"]
# The wide set lives in its own directory. Four of its clocks share a name with the originals
# but are not the same numbers: scripts/run_more_clocks.py extracts CpGs differently (GrimAge
# forced that) and fills missing betas differently. Mixing the two would compare predictions
# produced by different pipelines without saying so.
WIDE_DIR = "results/wide"
COHORTS = {"train": "GSE40279", "test": "GSE41169"}
TEST_MATRIX = "data/raw/GSE41169_series_matrix.txt.gz"
SEED = 20261201


def age_acceleration(df, cells=None):
    """Residual of predicted on chronological age, optionally also on cell composition.

    The unadjusted version is the field's standard definition. The adjusted version additionally
    regresses out estimated leukocyte proportions, which is the direct test of whether the
    clocks' shared variance is shared aging signal or shared composition.

    Proportions sum to one, so the design matrix would be singular with all of them plus an
    intercept. One column is dropped, which is the standard handling for compositional
    predictors and changes the fit not at all.
    """
    X = np.column_stack([np.ones(len(df)), df.age.values])
    if cells is not None:
        X = np.column_stack([X, cells.values[:, :-1]])
    beta, *_ = np.linalg.lstsq(X, df.predicted.values, rcond=None)
    return pd.Series(df.predicted.values - X @ beta, index=df.index)


def load(cohort, clocks, cells=None, directory="results"):
    out = {}
    for c in clocks:
        p = f"{directory}/{c}_{cohort}.csv"
        if not os.path.exists(p):
            sys.exit(f"missing {p}: run scripts/run_published_clocks.py first")
        out[c] = age_acceleration(pd.read_csv(p), cells)
    return pd.DataFrame(out)


def cell_proportions(cohort):
    """Estimated leukocyte proportions, or None if they have not been produced yet."""
    p = f"results/cell_proportions_{cohort}.csv"
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, index_col=0).reset_index(drop=True)


def parallel_analysis(X, n_iter, rng):
    """Eigenvalues of the observed correlation matrix against those from random data."""
    obs = np.sort(np.linalg.eigvalsh(np.corrcoef(X.T)))[::-1]
    n, k = X.shape
    draws = np.empty((n_iter, k))
    for i in range(n_iter):
        draws[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, k)).T)))[::-1]
    thresh = np.percentile(draws, 95, axis=0)
    return obs, thresh, int((obs > thresh).sum())


def tetrads(R, names):
    """All three tetrad differences for every quadruple of indicators."""
    out = []
    for quad in itertools.combinations(range(len(names)), 4):
        i, j, k, l = quad
        pairings = [((i, j), (k, l)), ((i, k), (j, l)), ((i, l), (j, k))]
        for (a, b), (c, d) in itertools.combinations(pairings, 2):
            out.append((quad, (a, b, c, d),
                        R[a[0], a[1]] * R[b[0], b[1]] - R[c[0], c[1]] * R[d[0], d[1]]))
    return out


def tetrad_test(X, names, n_boot, rng):
    R = np.corrcoef(X.T)
    base = tetrads(R, names)
    n = X.shape[0]
    boot = np.empty((n_boot, len(base)))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        Rb = np.corrcoef(X[idx].T)
        boot[b] = [t[2] for t in tetrads(Rb, names)]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    viol = [(base[i][0], float(base[i][2]), float(lo[i]), float(hi[i]))
            for i in range(len(base)) if lo[i] > 0 or hi[i] < 0]
    return len(base), viol


def loadings(X):
    """First principal component loadings of the correlation matrix."""
    R = np.corrcoef(X.T)
    w, v = np.linalg.eigh(R)
    pc1 = v[:, np.argmax(w)]
    return pc1 * np.sign(pc1.sum()), float(w.max() / len(R))


def tucker_phi(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def groups(path):
    """Case/control labels for GSE41169, excluding samples the series marks unused."""
    meta = read_metadata(path)
    excluded = np.zeros(len(meta), dtype=bool)
    for col in meta.columns:
        if col == "age":
            continue
        vals = meta[col].astype(str).str.lower().str.replace(" ", "")
        excluded |= vals.str.contains("used_in_analysis:no").values
    for col in meta.columns:
        vals = meta[col].astype(str)
        if (vals.str.contains("diagnos|schizo|control", case=False).any()
                and 1 < vals.nunique() <= 6):
            return vals[~excluded].reset_index(drop=True)
    sys.exit("no case/control column found")


def ensemble_vs_single(df, grp, rng, n_boot):
    """Does averaging clocks beat the typical single clock on a real group contrast?

    Under one-process-plus-noise, independent errors cancel when clocks are averaged, so the
    ensemble should show a larger standardised effect than the median single clock. Under
    different-biology, averaging mixes signals and the ensemble should sit no higher than the
    middle of the pack.

    Clocks are z-scored before averaging so that a clock with a wider spread in years does not
    dominate the mean by scale alone.
    """
    labels = sorted(grp.unique())
    if len(labels) != 2:
        # Keep the two largest classes; GSE41169 is case/control but the field is free text.
        labels = list(grp.value_counts().index[:2])
    a, b = (grp == labels[0]).values, (grp == labels[1]).values

    def cohen_d(x):
        xa, xb = x[a], x[b]
        sp = np.sqrt(((len(xa) - 1) * xa.var(ddof=1) + (len(xb) - 1) * xb.var(ddof=1))
                     / (len(xa) + len(xb) - 2))
        return (xb.mean() - xa.mean()) / sp if sp else np.nan

    z = (df - df.mean()) / df.std(ddof=1)
    singles = {c: float(cohen_d(z[c].values)) for c in df.columns}
    ens = z.mean(axis=1).values
    d_ens = float(cohen_d(ens))
    pv = stats.ttest_ind(ens[b], ens[a], equal_var=True).pvalue

    # Bootstrap the gap between the ensemble and the median single clock.
    n = len(df)
    gaps = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        zb, ab, bb = z.values[idx], a[idx], b[idx]
        if ab.sum() < 3 or bb.sum() < 3:
            continue

        def d(x, ab=ab, bb=bb):
            xa, xb = x[ab], x[bb]
            sp = np.sqrt(((len(xa) - 1) * xa.var(ddof=1) + (len(xb) - 1) * xb.var(ddof=1))
                         / (len(xa) + len(xb) - 2))
            return (xb.mean() - xa.mean()) / sp if sp else np.nan
        ds = [d(zb[:, j]) for j in range(zb.shape[1])]
        gaps.append(abs(d(zb.mean(axis=1))) - float(np.median(np.abs(ds))))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"labels": [str(x) for x in labels],
            "n_per_group": [int(a.sum()), int(b.sum())],
            "d_single": singles,
            "median_abs_d_single": float(np.median([abs(v) for v in singles.values()])),
            "max_abs_d_single": float(max(abs(v) for v in singles.values())),
            "d_ensemble": d_ens, "ensemble_p": float(pv),
            "gap_vs_median_single": float(abs(d_ens)
                                          - np.median([abs(v) for v in singles.values()])),
            "gap_ci": [float(lo), float(hi)],
            "ensemble_beats_median_single": bool(lo > 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--iter", type=int, default=2000)
    ap.add_argument("--out", default="results/ensemble_test.json")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    report = {"primary_clocks": PRIMARY, "excluded_by_design": BY_DESIGN_OPPOSED}

    variants = [("", None)]
    if any(cell_proportions(c) is not None for c in COHORTS):
        variants.append(("_cell_adjusted", True))

    sets = [("primary", PRIMARY, "results"),
            ("all_six", PRIMARY + BY_DESIGN_OPPOSED, "results")]
    if all(os.path.exists(f"{WIDE_DIR}/{c}_train.csv") for c in WIDE):
        sets.append(("wide_eight", WIDE, WIDE_DIR))

    for suffix, adjust in variants:
      for setname, clocks, where in sets:
        setname = setname + suffix
        report[setname] = {}
        load_vecs = {}
        for cohort, acc in COHORTS.items():
            cells = cell_proportions(cohort) if adjust else None
            if adjust and cells is None:
                continue
            df = load(cohort, clocks, cells, directory=where)
            X = df.values
            obs, thresh, nfac = parallel_analysis(X, args.iter, rng)
            pc1, var1 = loadings(X)
            load_vecs[cohort] = pc1
            # Each set and cohort gets its own stream, derived from the seed and their names.
            # With one shared generator, adding a clock set shifted how much randomness earlier
            # sets consumed and changed their bootstrap intervals: a borderline tetrad in the
            # cell-adjusted primary set flipped between 0 and 1 violations purely from that.
            # A result must not depend on what else the script happened to compute.
            # hashlib, not hash(): Python randomises string hashing per process, so hash()
            # here would make the output differ between runs, which is the opposite of the fix.
            digest = hashlib.sha256(f"{SEED}|{setname}|{acc}".encode()).digest()
            sub_rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
            n_tet, viol = tetrad_test(X, clocks, args.boot, sub_rng)
            report[setname][acc] = {
                "n": int(X.shape[0]), "clocks": clocks,
                "eigenvalues": obs.tolist(),
                "parallel_95th": thresh.tolist(),
                "n_components_retained": nfac,
                "pc1_variance_explained": var1,
                "pc1_loadings": dict(zip(clocks, pc1.tolist(), strict=True)),
                "n_tetrads": n_tet,
                "n_tetrad_violations": len(viol),
                "violations": [{"quad": [clocks[i] for i in q], "diff": d,
                                "ci": [lo, hi]} for q, d, lo, hi in viol],
            }
        if len(load_vecs) == 2:
            report[setname]["loading_congruence_across_cohorts"] = tucker_phi(
                load_vecs["train"], load_vecs["test"])
        if os.path.exists(TEST_MATRIX) and "test" in load_vecs:
            report[setname]["external_contrast"] = ensemble_vs_single(
                load("test", clocks, cell_proportions("test") if adjust else None,
                     directory=where),
                groups(TEST_MATRIX), rng, args.boot)

    print(f"{'set':24s} {'cohort':10s} {'n':>5s} {'PC1 var':>8s} {'factors':>8s} "
          f"{'tetrad violations':>19s}")
    for setname in [k for k in report if isinstance(report[k], dict)
                    and any(a in report[k] for a in COHORTS.values())]:
        for acc in COHORTS.values():
            if acc not in report[setname]:
                continue
            r = report[setname][acc]
            print(f"{setname:24s} {acc:10s} {r['n']:5d} "
                  f"{r['pc1_variance_explained']:7.1%} "
                  f"{r['n_components_retained']:8d} "
                  f"{r['n_tetrad_violations']:>8d} of {r['n_tetrads']:<8d}")
        if "loading_congruence_across_cohorts" in report[setname]:
            print(f"{'':24s} loading congruence across cohorts (Tucker phi): "
                  f"{report[setname]['loading_congruence_across_cohorts']:+.3f}")
    for setname in [k for k in report if isinstance(report[k], dict)]:
        e = report[setname].get("external_contrast")
        if not e:
            continue
        print(f"\n{setname}: GSE41169 {e['labels'][0]} (n={e['n_per_group'][0]}) vs "
              f"{e['labels'][1]} (n={e['n_per_group'][1]})")
        for c, v in e["d_single"].items():
            print(f"    {c:14s} d = {v:+.3f}")
        print(f"    {'ENSEMBLE':14s} d = {e['d_ensemble']:+.3f}  p = {e['ensemble_p']:.3f}")
        print(f"    gap over the median single clock: {e['gap_vs_median_single']:+.3f} "
              f"[{e['gap_ci'][0]:+.3f}, {e['gap_ci'][1]:+.3f}] -> "
              f"{'ensemble helps' if e['ensemble_beats_median_single'] else 'no detectable gain'}")
    with open(args.out, "w") as fh:
        json.dump(clean(report), fh, indent=2)
    print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
