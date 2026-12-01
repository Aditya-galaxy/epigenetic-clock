"""Pull our instrument SNPs out of any GWAS Catalog summary-statistics file.

The lifespan run hard-coded one study's URL and column names. Two more outcomes are needed and
neither uses the same header, so this takes both as arguments and normalises to the column names
the MR step expects: SNP, CHR, BP, ALLELE1 (effect), ALLELE0 (other), BETA, SE.

Outcomes are streamed and filtered rather than downloaded: these files hold millions of rows and
we need a few thousand.
"""
import argparse
import gzip
import io
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

UA = "epigenetic-clock-study/0.1 (student project; contact via repository)"
MQTLS = "data/godmc_cis_mqtls.json"

STUDIES = {
    "t2d": {
        "url": ("https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"
                "GCST006001-GCST007000/GCST006867/Xue_et_al_T2D_META_Nat_Commun_2018.gz"),
        "sep": None,                     # whitespace
        "cols": {"SNP": "SNP", "CHR": "CHR", "BP": "BP", "ALLELE1": "A1",
                 "ALLELE0": "A2", "BETA": "b", "SE": "se"},
        "note": "Xue et al. 2018, type 2 diabetes meta-analysis, GCST006867. Not among the eight "
                "outcomes Ying et al. used, so an association here is not circular.",
    },
    "height": {
        "url": ("https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"
                "GCST006001-GCST007000/GCST006901/"
                "Meta-analysis_Wood_et_al%2BUKBiobank_2018.txt.gz"),
        "sep": "\t",
        "cols": {"SNP": "SNP", "CHR": "CHR", "BP": "POS", "ALLELE1": "Tested_Allele",
                 "ALLELE0": "Other_Allele", "BETA": "BETA", "SE": "SE"},
        "note": "Wood et al. + UK Biobank 2018, adult height, GCST006901. A NEGATIVE CONTROL: "
                "height is not an ageing phenotype, so enrichment here would mean the clocks' "
                "CpGs are enriched for causal association with traits generally, and the T2D "
                "result would carry much less weight.",
    },
}


def wanted_rsids(path):
    mqtls = json.load(open(path))
    return {h["rsid"] for v in mqtls.values() for h in v
            if h.get("clumped") == 1 and h.get("rsid")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("study", choices=sorted(STUDIES))
    ap.add_argument("--out")
    args = ap.parse_args()
    study = STUDIES[args.study]
    out_path = args.out or f"data/{args.study}_instruments.tsv"

    if not os.path.exists(MQTLS):
        sys.exit(f"missing {MQTLS}: run scripts/fetch_mqtls.py first")
    want = wanted_rsids(MQTLS)
    print(f"{args.study}: {study['note']}")
    print(f"looking for {len(want)} instrument SNPs", flush=True)

    req = urllib.request.Request(study["url"], headers={"User-Agent": UA})
    found = scanned = 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    want_cols = ["SNP", "CHR", "BP", "ALLELE1", "ALLELE0", "BETA", "SE"]

    with urllib.request.urlopen(req, timeout=900) as raw:
        stream = gzip.open(raw, "rt") if study["url"].endswith(".gz") else io.TextIOWrapper(raw)
        header = stream.readline().split(study["sep"]) if study["sep"] is None \
            else stream.readline().rstrip("\n").split(study["sep"])
        header = [h.strip() for h in header]
        idx = {}
        for want_name, src in study["cols"].items():
            if src not in header:
                sys.exit(f"column {src!r} not in header: {header}")
            idx[want_name] = header.index(src)

        with open(out_path, "w") as out:
            out.write("\t".join(want_cols) + "\n")
            for line in stream:
                scanned += 1
                if scanned % 2_000_000 == 0:
                    print(f"  scanned {scanned:,}, matched {found}", flush=True)
                f = line.split(study["sep"]) if study["sep"] is None \
                    else line.rstrip("\n").split(study["sep"])
                if len(f) <= max(idx.values()):
                    continue
                if f[idx["SNP"]] not in want:
                    continue
                out.write("\t".join(f[idx[c]].strip() for c in want_cols) + "\n")
                found += 1
                if found == len(want):
                    break

    print(f"scanned {scanned:,}; matched {found} of {len(want)}")
    print(f"written {out_path}")


if __name__ == "__main__":
    main()
