"""Estimate leukocyte proportions for each sample by constrained projection onto the reference.

The method is Houseman's: for a sample's beta vector b at the marker probes and a reference
matrix R of mean beta per cell type, solve for the mixing weights w that best reconstruct b,
subject to w >= 0. Non-negative least squares gives exactly that. The weights are the estimated
proportions.

The sum of the raw weights is kept and reported rather than normalised away. Under a correct
reference and a well-posed problem it should land near 1 without being constrained to, so a sum
far from 1 is evidence the reference does not span the sample's composition. Normalising first
would hide that.

Three validations, because a deconvolution that returns plausible-looking numbers for the wrong
reasons is the main hazard:

  1. The reference dataset's own whole-blood samples are deconvolved. Their estimated composition
     is checkable against known blood composition: granulocytes dominate at roughly half to
     two-thirds, lymphocyte subsets make up most of the rest.
  2. Reconstruction error. A sample whose methylation the reference cannot reproduce gives a
     large residual, and that is reported per cohort rather than assumed small.
  3. Known age associations. Granulocyte proportion rises with age and CD8 T cells fall; these
     are well established in immunology and are not used in fitting, so recovering them is
     evidence the estimates track real composition rather than array noise.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from src.data import load_betas, read_metadata

COHORTS = {"train": ("GSE40279", "data/raw/GSE40279_series_matrix.txt.gz"),
           "test": ("GSE41169", "data/raw/GSE41169_series_matrix.txt.gz")}
PREPARED = "data/prepared.npz"
REFERENCE_SELF = ("GSE35069_wholeblood", "data/raw/GSE35069_series_matrix.txt.gz")


def deconvolve(betas, ref):
    """NNLS per sample. Returns proportions, raw weight sums, and relative residuals."""
    shared = [p for p in ref.index if p in betas.columns]
    R = ref.loc[shared].values
    B = betas[shared].values
    w = np.zeros((len(B), R.shape[1]))
    resid = np.zeros(len(B))
    for i, b in enumerate(B):
        ok = np.isfinite(b)
        if ok.sum() < 0.5 * len(b):
            w[i] = np.nan
            resid[i] = np.nan
            continue
        wi, rn = nnls(R[ok], b[ok])
        w[i] = wi
        resid[i] = rn / np.linalg.norm(b[ok])
    raw_sum = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prop = w / raw_sum[:, None]
    return (pd.DataFrame(prop, index=betas.index, columns=ref.columns),
            pd.Series(raw_sum, index=betas.index),
            pd.Series(resid, index=betas.index), len(shared))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", default="data/cell_reference.csv")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--report", default="results/cell_composition.json")
    args = ap.parse_args()

    ref = pd.read_csv(args.reference, index_col=0)
    print(f"reference: {ref.shape[0]} markers, {ref.shape[1]} cell types "
          f"({', '.join(ref.columns)})\n")

    report = {"reference_markers": int(ref.shape[0]), "cell_types": list(ref.columns)}

    # Validation 1: the reference study's own whole-blood samples.
    acc, path = REFERENCE_SELF
    meta = read_metadata(path)
    wb = [s for s, row in meta.iterrows()
          if any(isinstance(v, str) and "whole blood" in v.lower() for v in row)]
    if wb:
        betas = load_betas(path, keep=ref.index)
        prop, rs, res, nshared = deconvolve(betas.loc[wb], ref)
        print(f"VALIDATION on {len(wb)} whole-blood samples from the reference study:")
        print(prop.mean().round(3).to_string())
        print(f"  raw weight sum {rs.mean():.3f} (1.0 expected without being constrained to it)")
        print(f"  relative reconstruction residual {res.mean():.3f}\n")
        report["whole_blood_validation"] = {
            "n": len(wb), "mean_proportions": prop.mean().round(4).to_dict(),
            "mean_raw_weight_sum": float(rs.mean()),
            "mean_relative_residual": float(res.mean())}

    # The clock outputs exclude samples the series marks unused, and they carry no sample ids,
    # so they are positional. GSE41169 has 95 samples but 89 usable ones. Writing proportions for
    # all 95 would silently misalign every downstream row against the clock predictions. The
    # sample order recorded during data preparation is the authority, so the proportions are
    # restricted and reordered to match it.
    prepared = np.load(PREPARED, allow_pickle=True) if os.path.exists(PREPARED) else None

    for cohort, (acc, path) in COHORTS.items():
        meta = read_metadata(path)
        betas = load_betas(path, keep=ref.index)
        prop, rs, res, nshared = deconvolve(betas, ref)
        if prepared is not None:
            key = f"{cohort[:2]}_idx"
            order = [str(x) for x in prepared[key]]
            miss = [s for s in order if s not in prop.index]
            if miss:
                sys.exit(f"{cohort}: {len(miss)} prepared samples absent from the betas")
            dropped = len(prop) - len(order)
            prop, rs, res = prop.loc[order], rs.loc[order], res.loc[order]
            print(f"  aligned to prepared.npz order: {len(order)} samples"
                  f"{f', {dropped} excluded' if dropped else ''}")
        prop.to_csv(f"{args.out_dir}/cell_proportions_{cohort}.csv")
        ages = meta.loc[prop.index, "age"]
        rows = {}
        for c in prop.columns:
            m = prop[c].notna() & ages.notna()
            r, p = stats.pearsonr(ages[m], prop.loc[m, c])
            rows[c] = {"mean": float(prop[c].mean()), "r_with_age": float(r),
                       "p_with_age": float(p)}
        print(f"{acc} (n={len(prop)}, {nshared} of {len(ref)} markers present)")
        print(f"  raw weight sum {rs.mean():.3f}, residual {res.mean():.3f}")
        for c, v in rows.items():
            print(f"    {c:6s} mean {v['mean']:.3f}   r with age {v['r_with_age']:+.3f} "
                  f"(p = {v['p_with_age']:.2g})")
        gran = rows.get("Gran", {}).get("r_with_age", np.nan)
        cd8 = rows.get("CD8T", {}).get("r_with_age", np.nan)
        print(f"  expected signs: Gran rises with age (got {gran:+.3f}), "
              f"CD8T falls (got {cd8:+.3f})\n")
        report[acc] = {"n": len(prop), "markers_present": nshared,
                       "mean_raw_weight_sum": float(rs.mean()),
                       "mean_relative_residual": float(res.mean()),
                       "per_cell_type": rows}

    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"written {args.report} and per-cohort proportion tables")


if __name__ == "__main__":
    main()
