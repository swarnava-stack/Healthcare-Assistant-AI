"""
Patient-level train/val/test split. Refuses to leak one patient across splits.

  python -m src.splits --manifest manifests/ct.csv --out manifests/ct_split.csv

Adds/rewrites the `split` column and prints a leakage report. Exit code is
non-zero if any patient_key appears in more than one split, which should be
impossible by construction and is only a guard against a corrupt input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def split_patients(df: pd.DataFrame, seed: int = 13,
                   fracs: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> dict[str, str]:
    # a patient takes the majority label of their scans
    per_patient = (df.groupby("patient_key")["label"]
                     .agg(lambda s: int(round(s.mean())))
                     .rename("y").reset_index())

    assign: dict[str, str] = {}
    for cls in sorted(per_patient["y"].unique()):
        grp = per_patient[per_patient["y"] == cls].sample(frac=1.0, random_state=seed + int(cls))
        keys = list(grp["patient_key"])
        n = len(keys)
        n_test = max(1, round(n * fracs[2]))
        n_val = max(1, round(n * fracs[1]))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise SystemExit(
                f"[fatal] class {cls} has only {n} patients; cannot make 3 splits. "
                "Collect more data or drop to train/test only."
            )
        for i, k in enumerate(keys):
            assign[k] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return assign


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest, dtype={"patient_key": str, "scan_id": str,
                                           "patient_id": str, "split": str})
    if df.empty:
        raise SystemExit("[fatal] empty manifest")
    # patient keys are hashes; force to str even if pandas coerced a numeric-looking one
    df["patient_key"] = df["patient_key"].astype(str)
    df["split"] = df["patient_key"].map(split_patients(df, args.seed))
    if df["split"].isna().any():
        raise SystemExit("[fatal] some rows got no split; manifest is inconsistent")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"wrote {args.out}")
    print("\nscans per split x label:")
    print(pd.crosstab(df["split"], df["label"]))
    print("\npatients per split x label:")
    print(pd.crosstab(df.drop_duplicates("patient_key")["split"],
                      df.drop_duplicates("patient_key")["label"]))
    leak = (df.groupby("patient_key")["split"].nunique() > 1).sum()
    print(f"\npatients in more than one split: {leak}")
    if leak:
        print("[fatal] leakage detected", file=sys.stderr)
        return 1

    te = df[df.split == "test"]
    if te["label"].nunique() < 2:
        print("[fatal] test split has a single class; recalibrate split ratios", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
