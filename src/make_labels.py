"""
Build and check the labels spreadsheet when your scans are all in one folder.

Step 1 -- create a template (every file listed, label column empty):

    python -m src.make_labels --root data/ct --out labels/ct.csv

Step 2 -- open labels/ct.csv in Excel or Google Sheets, type 1 (cancer) or
          0 (not cancer) in the `label` column, add patient_id if you know it,
          save as CSV.

Step 3 -- check it before using it:

    python -m src.make_labels --root data/ct --check labels/ct.csv

Step 4 -- build the manifest:

    python -m src.manifest --root data/ct --modality ct --labels labels/ct.csv --out manifests/ct.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

IMG_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_files(root: Path) -> list[str]:
    return sorted(
        str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_SUFFIXES
    )


def write_template(root: Path, out: Path, existing: Path | None) -> int:
    files = list_files(root)
    if not files:
        print(f"[fatal] no image files under {root}", file=sys.stderr)
        print(f"        looked for: {sorted(IMG_SUFFIXES)}", file=sys.stderr)
        return 1

    prior: dict[str, dict] = {}
    if existing and existing.exists():
        with existing.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                p = (row.get("path") or "").strip().replace("\\", "/")
                if p:
                    prior[p] = row

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "patient_id", "notes"])
        for p in files:
            old = prior.get(p, {})
            w.writerow([p, old.get("label", ""), old.get("patient_id", ""),
                        old.get("notes", "")])

    print(f"wrote {out}  files={len(files)}")
    print("\nNext:")
    print(f"  1. open {out} in Excel or Google Sheets")
    print("  2. put 1 (cancer) or 0 (not cancer) in the label column of every row")
    print("  3. save as CSV (keep it UTF-8)")
    print(f"  4. run: python -m src.make_labels --root {root} --check {out}")
    if prior:
        kept = sum(1 for p in files if prior.get(p, {}).get("label", "").strip())
        print(f"\n[info] kept {kept} labels you had already filled in")
    return 0


def check(root: Path, labels: Path) -> int:
    files = list_files(root)
    on_disk = set(files)

    rows: list[dict] = []
    with labels.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing_cols = {"path", "label"} - set(reader.fieldnames or [])
        if missing_cols:
            print(f"[fatal] spreadsheet is missing columns: {sorted(missing_cols)}", file=sys.stderr)
            print(f"        found: {reader.fieldnames}", file=sys.stderr)
            return 1
        rows = list(reader)

    problems: list[str] = []
    warnings: list[str] = []

    labelled: dict[str, int] = {}
    blank = 0
    bad = 0
    errored_paths: set[str] = set()
    for i, row in enumerate(rows, start=2):  # start=2 because of the header
        p = (row.get("path") or "").strip().replace("\\", "/")
        raw = (row.get("label") or "").strip()

        if p not in on_disk:
            problems.append(f"line {i}: path not found on disk -> {p[:70]}")
            errored_paths.add(p)
            continue
        if raw == "":
            blank += 1
            continue
        if raw not in {"0", "1"}:
            try:
                if float(raw) in (0.0, 1.0):
                    raw = str(int(float(raw)))
                else:
                    raise ValueError
            except ValueError:
                bad += 1
                problems.append(f"line {i}: label must be 0 or 1, got {raw!r}")
                errored_paths.add(p)
                continue
        labelled[p] = int(raw)

    unlabelled_files = sorted(on_disk - set(labelled) - errored_paths)

    print(f"files on disk : {len(on_disk)}")
    print(f"rows in sheet : {len(rows)}")
    print(f"labelled      : {len(labelled)}")
    print(f"blank label   : {blank}")
    print(f"not in sheet  : {len(unlabelled_files)}")

    if labelled:
        c = Counter(labelled.values())
        n = sum(c.values())
        print(f"\nclass balance : 0 (benign) = {c[0]}  1 (cancer) = {c[1]}")
        for cls, count in c.items():
            pct = count / n
            if pct < 0.15:
                warnings.append(
                    f"class {cls} is only {pct:.0%} of your data; metrics will be unstable"
                )

        pat = Counter(
            (r.get("patient_id") or "").strip() for r in rows
            if labelled.get((r.get("path") or "").strip().replace("\\", "/")) is not None
            and (r.get("patient_id") or "").strip()
        )
        if pat:
            print(f"patients      : {len(pat)}")
            shared = [p for p, c2 in pat.items() if c2 > 1]
            if shared:
                print(f"               {len(shared)} patients have several scans (expected for CT)")
        else:
            warnings.append(
                "no patient_id column filled in. The split will guess patients from "
                "filenames, which may put one patient in both train and test. "
                "Fill patient_id if you can."
            )

    if unlabelled_files:
        warnings.append(
            f"{len(unlabelled_files)} file(s) on disk have no label and will be ignored. "
            f"e.g. {unlabelled_files[:3]}"
        )
    if bad:
        problems.append(f"{bad} row(s) had a label that is not 0 or 1")

    if warnings:
        print("\n[warnings]")
        for w in warnings:
            print(f"  - {w}")

    if problems:
        print(f"\n[errors] {len(problems)}")
        for pr in problems[:20]:
            print(f"  - {pr}")
        if len(problems) > 20:
            print(f"  ... and {len(problems) - 20} more")
        return 1

    if not labelled:
        print("\n[fatal] nothing is labelled yet. Fill the label column first.", file=sys.stderr)
        return 1

    c = Counter(labelled.values())
    if len(c) == 1:
        print("\n[fatal] every row has the same label. Both classes are required.",
              file=sys.stderr)
        return 1

    print("\n[ok] labelling looks usable. Next:")
    print(f"  python -m src.manifest --root {root} --modality ct --labels {labels} --out manifests/ct.csv")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="write a template here")
    ap.add_argument("--check", type=Path, help="validate an existing spreadsheet")
    ap.add_argument("--merge", type=Path, help="keep labels already filled in this file")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"[fatal] root folder not found: {args.root}", file=sys.stderr)
        return 1

    if args.check:
        return check(args.root, args.check)
    if args.out:
        return write_template(args.root, args.out, args.merge)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
