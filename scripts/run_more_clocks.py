"""Run a wider set of published clocks, so the one-factor model is over-identified.

The dimensionality analysis in this repository rests on four clocks. A one-factor model over four
indicators has two degrees of freedom and yields three tetrad differences, so it is the sharpest
test available at that width and not a powerful one. Eight indicators give twenty degrees of
freedom and seventy quadruples, which is a real test rather than a just-identified one.

The eight span what the field offers rather than repeating one family: four trained on
chronological age (Horvath multi-tissue, Horvath skin and blood, Hannum, Lin), two on phenotype
or mortality (PhenoAge, GrimAge version 2), one on rate of change (DunedinPACE), and one selected
by epigenome-wide Mendelian randomisation (CausAge). DamAge and AdaptAge stay out, as before,
because they were built to oppose one another.

Two things here are not incidental.

GrimAge needs sex, and biolearn's standard is 0 for female and 1 for male. Passing the common
1-and-2 coding instead silently marks every sample male, so sex is parsed to that standard
explicitly and the counts are printed for checking.

DunedinPACE is broken in biolearn under pandas 3. Its quantile normalisation writes into the
array returned by `.values`, which copy-on-write now makes read-only, and copy-on-write can no
longer be disabled. The shim below copies the array before that write. It changes no arithmetic
and is applied in the narrowest place that works, rather than by pinning an old pandas.
"""
import argparse
import hashlib
import importlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# src.torch_stub MUST be imported before anything from biolearn, which imports torch at module
# level. It is loaded through importlib rather than with an import statement because an import
# sorter will happily move a statement above this line and reintroduce the failure; a function
# call cannot be reordered. This exact break happened once already.
importlib.import_module("src.torch_stub")

import biolearn.dunedin_pace as _dp

_orig_qn = _dp.quantile_normalize_using_target


def _writable_qn(matrix, target, *a, **k):
    """biolearn writes into a read-only array under pandas copy-on-write; give it a copy."""
    return _orig_qn(np.array(matrix, copy=True, order="C"), target, *a, **k)


_dp.quantile_normalize_using_target = _writable_qn

from biolearn.data_library import GeoData
from biolearn.model_gallery import ModelGallery

from src.data import load_cohort, read_metadata

COHORTS = {"train": "data/raw/GSE40279_series_matrix.txt.gz",
           "test": "data/raw/GSE41169_series_matrix.txt.gz"}
CLOCKS = ["Horvathv1", "Horvathv2", "Hannum", "Lin",
          "PhenoAge", "GrimAgeV2", "DunedinPACE", "YingCausAge"]
# GrimAge returns its sub-scores as well; this is the column that holds the age itself.
AGE_COLUMN = {"GrimAgeV2": "DNAmGrimAge"}
CACHE_DIR = "data/wide_clock_cache"


def model_cpgs(model):
    """The CpG sites a clock actually reads.

    Most biolearn clocks index their coefficient table by CpG. GrimAge does not: it indexes by
    sub-model name (DNAmGDF15 and so on) and keeps the CpG in a `var` column. Reading the index
    for GrimAge therefore returns no CpGs at all, every lookup misses, and every site is filled
    with a column mean. The clock then has no methylation left to read and predicts almost
    perfectly from the age covariate it is handed: r = 0.998 with chronological age, on 894,784
    filled values. That is an artefact that would have passed for a well-behaved indicator in a
    factor analysis, which is exactly where it would have done the most damage.
    """
    coef = model.coefficients
    if "var" in coef.columns:
        values = coef["var"].astype(str)
    else:
        values = coef.index.astype(str)
    # Illumina probe ids begin cg, ch or rs. An earlier version kept only "cg" and silently
    # discarded six probes that carry real coefficients and are present in both cohorts: two in
    # Hannum, four in CausAge. Throwing away available data and letting biolearn freeze those
    # sites at reference medians moved Hannum by up to 1.7 years.
    return sorted({v for v in values if v.startswith(("cg", "ch.", "rs"))})


def parse_sex(meta):
    """Sex to biolearn's standard: 0 female, 1 male, NaN unknown."""
    out = []
    for _, row in meta.iterrows():
        text = " ".join(str(v) for v in row if isinstance(v, str)).lower()
        m = re.search(r"(?:gender|sex)\s*:\s*([a-z]+)", text)
        token = m.group(1) if m else ""
        if token.startswith("f"):
            out.append(0)
        elif token.startswith("m"):
            out.append(1)
        else:
            out.append(np.nan)
    return pd.Series(out, index=meta.index, dtype="float64")


def author_exclusions(meta):
    flag = np.zeros(len(meta), dtype=bool)
    for col in meta.columns:
        if col == "age":
            continue
        vals = meta[col].astype(str).str.lower().str.replace(" ", "")
        flag |= vals.str.contains("used_in_analysis:no").values
    return pd.Series(flag, index=meta.index)


def cache_path(cohort, cpgs):
    """Keyed by the CpG set, so adding a clock can never reuse a cache that lacks its sites."""
    digest = hashlib.sha256(("\n".join(cpgs)).encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{cohort}_{digest}.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Its own directory, never "results". Four of these clocks share a name with the ones
    # scripts/run_published_clocks.py produces, and writing beside them silently replaced
    # predictions that published numbers already rested on. The CpG extraction and the
    # missing-value fill differ between the two scripts, so the values are not interchangeable.
    ap.add_argument("--out-dir", default="results/wide")
    ap.add_argument("--report", default="results/wide_clock_run.json")
    args = ap.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    gallery = ModelGallery()
    models = {name: gallery.get(name) for name in CLOCKS}
    cpgs = sorted({c for m in models.values() for c in model_cpgs(m)})
    print(f"{len(CLOCKS)} clocks, {len(cpgs)} distinct CpGs")
    for name, m in models.items():
        print(f"    {name:14s} {len(model_cpgs(m)):5d} CpGs")
    print()

    report = {"clocks": CLOCKS, "n_cpgs": len(cpgs), "cohorts": {}}
    for cohort, path in COHORTS.items():
        cp = cache_path(cohort, cpgs)
        meta = read_metadata(path)
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=True)
            X = pd.DataFrame(z["X"], index=z["idx"], columns=z["cols"])
            age = pd.Series(z["age"], index=z["idx"])
            print(f"{cohort}: cached betas ({cp})")
        else:
            print(f"{cohort}: streaming {path} for {len(cpgs)} CpGs", flush=True)
            X, age, meta_full = load_cohort(path, keep=cpgs)
            excluded = author_exclusions(meta_full)
            if excluded.any():
                print(f"  dropping {int(excluded.sum())} samples marked "
                      f"'used_in_analysis: no'")
                X, age = X.loc[~excluded], age.loc[~excluded]
            np.savez_compressed(cp, X=X.values, age=age.values,
                                idx=X.index.to_numpy(), cols=np.array(X.columns))
        sex = parse_sex(meta).reindex(X.index)
        print(f"  n={len(X)}  sex: {int((sex == 0).sum())} female, "
              f"{int((sex == 1).sum())} male, {int(sex.isna().sum())} unknown")
        if sex.isna().any():
            sys.exit(f"{cohort}: sex missing for {int(sex.isna().sum())} samples; "
                     "GrimAge cannot be run without it")

        gmeta = pd.DataFrame({"age": age, "sex": sex}, index=X.index)
        per = {}
        for name, model in models.items():
            need = model_cpgs(model)
            frame = X.reindex(columns=need)
            # Two different kinds of missingness, which an earlier version reported as one
            # number and claimed to fix. A column absent from the cohort entirely is all-NaN,
            # and fillna(frame.mean()) cannot fill it: the mean of an all-NaN column is NaN, so
            # every value survived the fill and reached biolearn, which imputed it from its own
            # reference medians. Scattered per-sample gaps are genuinely mean-filled. They are
            # counted separately now, and a clock missing whole columns is flagged, because a
            # site frozen at an external median contributes no between-sample variance and is
            # not the same thing as a filled gap.
            absent = [c for c in need if c not in X.columns or frame[c].isna().all()]
            scattered = int(frame.drop(columns=absent).isna().sum().sum())
            frame = frame.fillna(frame.mean())
            out = model.predict(GeoData(metadata=gmeta, dnam=frame.T.copy()))
            col = AGE_COLUMN.get(name, "Predicted")
            if col not in out.columns:
                sys.exit(f"{name}: expected column {col!r}, got {list(out.columns)}")
            pred = out[col].reindex(frame.index).values
            pd.DataFrame({"age": age.values, "predicted": pred}).to_csv(
                f"{args.out_dir}/{name}_{cohort}.csv", index=False)
            r = float(np.corrcoef(age.values, pred)[0, 1])
            frac = len(absent) / len(need)
            per[name] = {"n_cpgs": len(need), "cpgs_absent_from_cohort": len(absent),
                         "fraction_absent": frac,
                         "scattered_values_mean_filled": scattered,
                         "r_with_age": r, "mean_prediction": float(np.mean(pred))}
            flag = "  <-- degraded input" if frac > 0.02 else ""
            print(f"    {name:14s} r with age {r:+.3f}   absent CpGs {len(absent):4d}"
                  f" ({frac:5.1%})   mean-filled {scattered}{flag}")
        report["cohorts"][cohort] = {"n": len(X), "per_clock": per}
        print()

    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"written per-clock predictions and {args.report}")


if __name__ == "__main__":
    main()
