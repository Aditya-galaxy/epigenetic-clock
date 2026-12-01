"""Build a leukocyte deconvolution reference from purified cells, from a GEO accession.

Why build it rather than import one. The standard blood reference (Houseman et al. 2012, and the
IDOL refinement) ships inside R/Bioconductor packages. Depending on one would put an R
installation between this repository and a result, and would hide the reference's construction
behind a package version. The reference's own source data is public: Reinius et al. (2012)
profiled purified leukocyte populations on the same Illumina 450K platform as both cohorts here
(GSE35069, GPL13534). Building from that keeps the whole chain reproducible from accessions.

Method. For each purified cell type, a one-versus-rest t-statistic at every probe; the most
hypermethylated and most hypomethylated probes per cell type become markers, which is the
selection Houseman describes. The reference is the mean beta of each cell type at the union of
markers.

Mixtures are excluded from the reference. Whole blood and PBMC samples are mixtures of the very
populations being estimated, so including them would corrupt the basis. They are kept aside
because whole blood provides an honest validation target: deconvolving it should return
proportions matching known blood composition.
"""
import argparse
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from src.data import load_betas, read_metadata

REFERENCE = "data/raw/GSE35069_series_matrix.txt.gz"

# Purified populations that make up whole blood. The names are matched case-insensitively
# against the GEO characteristics text, which is free-form.
CELL_PATTERNS = {
    "CD4T": r"cd4\+?\s*t|cd4\b",
    "CD8T": r"cd8\+?\s*t|cd8\b",
    "NK":   r"cd56|\bnk\b|natural killer",
    "Bcell": r"cd19|\bb[\s-]*cells?\b",
    "Mono": r"cd14|monocyte",
    "Gran": r"granulocyte",
    "Neu":  r"neutrophil",
    "Eos":  r"eosinophil",
}
MIXTURES = r"whole blood|pbmc|peripheral blood mononuclear"
# Granulocytes are neutrophils plus eosinophils. Using the granulocyte samples directly avoids
# double-counting; Neu and Eos are recorded but not used as separate reference classes.
DEFAULT_TYPES = ["CD8T", "CD4T", "NK", "Bcell", "Mono", "Gran"]


def label(row):
    text = " ".join(str(v) for v in row if isinstance(v, str)).lower()
    if re.search(MIXTURES, text):
        return "MIXTURE"
    for name, pat in CELL_PATTERNS.items():
        if re.search(pat, text):
            return name
    return "UNKNOWN"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", default=REFERENCE)
    ap.add_argument("--per-type", type=int, default=50,
                    help="markers per cell type per direction (hyper and hypo)")
    ap.add_argument("--out", default="data/cell_reference.csv")
    ap.add_argument("--report", default="results/cell_reference_build.json")
    args = ap.parse_args()

    meta = read_metadata(args.reference)
    labels = pd.Series([label(r) for r in meta.itertuples(index=False)], index=meta.index)
    print("samples by label:")
    print(labels.value_counts().to_string())
    types = [t for t in DEFAULT_TYPES if (labels == t).sum() >= 3]
    missing = [t for t in DEFAULT_TYPES if t not in types]
    if missing:
        sys.exit(f"too few samples for {missing}; cannot build a reference")

    print(f"\nloading {args.reference} (all probes, 60 samples)")
    betas = load_betas(args.reference)          # samples x probes
    betas = betas.loc[labels.index]
    print(f"  {betas.shape[1]} probes, {betas.shape[0]} samples")

    pure = labels[labels.isin(types)]
    X = betas.loc[pure.index]
    ok = X.notna().all(axis=0)
    X = X.loc[:, ok]
    print(f"  {int(ok.sum())} probes complete across purified samples")

    markers = set()
    per_type = {}
    for t in types:
        a = X[(pure == t).values]
        b = X[(pure != t).values]
        tstat, _ = stats.ttest_ind(a.values, b.values, axis=0, equal_var=False)
        tstat = np.nan_to_num(tstat)
        order = np.argsort(tstat)
        hypo = X.columns[order[:args.per_type]].tolist()
        hyper = X.columns[order[-args.per_type:]].tolist()
        per_type[t] = {"hyper": hyper, "hypo": hypo}
        markers.update(hyper + hypo)
    markers = sorted(markers)
    print(f"\n{len(markers)} marker probes from {len(types)} cell types")

    ref = pd.DataFrame({t: X.loc[(pure == t).values, markers].mean(axis=0) for t in types})
    ref.index.name = "probe"
    ref.to_csv(args.out)

    # Separation check: a usable marker panel should distinguish the cell types clearly.
    corr = ref.corr()
    print("\nbetween-cell-type correlation of the reference profiles "
          "(lower is better separation):")
    print(corr.round(2).to_string())

    with open(args.report, "w") as fh:
        json.dump({"source": args.reference, "accession": "GSE35069",
                   "platform": "GPL13534",
                   "n_samples_total": len(labels),
                   "labels": labels.value_counts().to_dict(),
                   "cell_types": types,
                   "n_markers": len(markers),
                   "markers_per_type": {t: len(v["hyper"]) + len(v["hypo"])
                                        for t, v in per_type.items()},
                   "reference_profile_correlations": corr.round(4).to_dict()}, fh, indent=2)
    print(f"\nwritten {args.out} and {args.report}")


if __name__ == "__main__":
    main()
