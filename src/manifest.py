"""
Build the one table everything else reads: manifest.csv

Usage
  # labels inferred from folder names (contains 'malig'/'cancer' -> 1, 'benign'/'normal' -> 0)
  python -m src.manifest --root data/ct --modality ct --out manifests/ct.csv

  # labels from an existing CSV (columns: path,label  or  path,label,patient_id)
  python -m src.manifest --root data/ct --modality ct --labels data/ct_labels.csv --out manifests/ct.csv

Output columns:
  scan_id, path, modality, patient_id, patient_key, label, source, split

The important column is patient_key. Splits MUST be made on it, never on scan_id.
If a real PatientID / patient column exists we use it. Otherwise we derive a
filename-based guess and set patient_key_source to one of
'filename_slice_marker', 'filename_series_marker' or 'filename_unique' so you
know exactly how patients were grouped.
the split may be wrong. Never silently trust the guess.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

IMG_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Spelling variants matter: the widely used IQ-OTH/NCCD Kaggle mirror ships its
# folders as "Bengin cases" / "Malignant cases" / "Normal cases". Matching only
# exact words made 'bengin' fall through to the parent folder name
# ("...lung cancer dataset") and label every benign scan MALIGNANT.
POS_WORDS = ("malig", "malgn", "cancer", "carcino", "tumour", "tumor", "positive")
NEG_WORDS = ("benign", "benin", "bengin", "benig", "normal", "negative", "healthy")

# Words that describe the COLLECTION, not the class. If a folder name contains
# one of these plus a class word, the class word wins (handled by scanning the
# most specific path segment first, below).
COLLECTION_WORDS = ("dataset", "datasets", "cases", "images", "archive")


def _classify_segment(seg: str) -> int | None:
    """Return 1/0 for an unambiguous class folder name, else None."""
    low = seg.lower().strip()

    # "non-malignant" contains 'malig'; resolve it as benign first.
    if "non-malig" in low or "nonmalig" in low or "non malig" in low:
        return 0

    has_pos = any(w in low for w in POS_WORDS)
    has_neg = any(w in low for w in NEG_WORDS)

    # A folder named "... lung cancer dataset" describes the collection, not a
    # class. Without this, files sitting directly in such a folder would all be
    # labelled malignant. Only 'cancer' is this ambiguous; 'malignant' is not.
    if has_pos and "cancer" in low and any(w in low for w in COLLECTION_WORDS):
        return None

    if has_pos and has_neg:
        # e.g. "malignant and benign cases" -- genuinely ambiguous, refuse.
        return None
    if has_neg:
        return 0
    if has_pos:
        return 1
    return None


def label_from_path(p: Path) -> int | None:
    """
    Walk from the most specific folder outwards and return the first clear
    answer. This is what makes "Bengin cases/Bengin case (1).jpg" work: the
    nearest folder decides, and the ancestor folder named "... lung cancer
    dataset" is never consulted for that file.
    """
    for part in reversed(p.parts[:-1]):  # skip the filename itself
        label = _classify_segment(part)
        if label is not None:
            return label
    # Fall back to the filename only when no folder gave an answer.
    return _classify_segment(p.stem)


def guess_patient_key(p: Path) -> tuple[str, str]:
    """
    Last-resort patient grouping, used only when there is no patient_id column
    and no DICOM PatientID tag.

    Deliberately conservative:

      patient07_slice3.dcm  -> patient07   (slice marker present: group)
      LIDC-0001.1.1.1.png   -> LIDC-0001   (series marker present: group)
      scan_0.dcm            -> scan_0      (no marker: each file stands alone)

    The earlier version stripped any trailing number, which turned
    scan_0..scan_11 into a single "patient" and made the split fail. Guessing
    wrong in either direction is costly, so we only group on an explicit
    slice/series marker and otherwise treat each file as its own patient --
    and the manifest reports which choice was made.
    """
    stem = p.stem

    # explicit slice / series / image index markers
    m = re.match(r"^(.*?)[_\-\. ](?:slice|img|image|series)[_\-\. ]?(\d{1,4})$", stem, re.I)
    if m and m.group(1).strip():
        return m.group(1).lower(), "filename_slice_marker"

    # dotted series numbers, e.g. LIDC-IDRI-0001.1.1.1.1.1
    m = re.match(r"^(.*?)\.\d{1,3}(?:\.\d{1,3}){2,}$", stem)
    if m and m.group(1).strip():
        return m.group(1).lower(), "filename_series_marker"

    return stem.lower(), "filename_unique"


def read_dicom_patient_id(path: Path) -> str | None:
    try:
        import pydicom
    except ImportError:
        return None
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    except Exception:
        return None
    pid = getattr(ds, "PatientID", None)
    if pid:
        # hash it: never keep raw identifiers in the manifest
        return hashlib.sha256(str(pid).encode()).hexdigest()[:16]
    return None


def load_label_csv(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row.get("path") or row.get("file") or "").strip().replace("\\", "/")
            if not key:
                continue
            try:
                lab = int(float(row.get("label", "")))
            except (TypeError, ValueError):
                continue
            out[key] = {"label": lab, "patient_id": (row.get("patient_id") or "").strip() or None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--modality", required=True, choices=["ct", "cxr"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--source", default=None, help="dataset name, e.g. LIDC / IQ-OTH")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"[fatal] root not found: {args.root}", file=sys.stderr)
        return 1

    label_map = load_label_csv(args.labels) if args.labels else {}
    root_resolved = args.root.resolve()

    files = [p for p in sorted(args.root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_SUFFIXES]
    if not files:
        print(f"[fatal] no image files under {args.root} (suffixes {sorted(IMG_SUFFIXES)})", file=sys.stderr)
        return 1

    rows, skipped = [], []
    pid_classes: dict[str, set[str]] = {}
    for p in files:
        rel = str(p.resolve().relative_to(root_resolved)).replace("\\", "/")
        rec = label_map.get(rel) or label_map.get(p.name)
        label = rec["label"] if rec else label_from_path(p)

        pid, pid_source = (rec.get("patient_id"), "csv") if rec and rec.get("patient_id") else (None, None)
        if not pid:
            pid = read_dicom_patient_id(p)
            pid_source = "dicom" if pid else None
        if not pid:
            pid, pid_source = guess_patient_key(p)

        if label is None:
            skipped.append((rel, "no_label"))
            continue

        # Namespace the patient id by its folder. Without this, 'patient00' from
        # the malignant folder and 'patient00' from the benign folder collapse
        # into one patient -- silently mixing classes.
        parts = rel.split("/")
        namespace = parts[0] if len(parts) > 1 else ""
        if namespace:
            pid_classes.setdefault(str(pid).lower(), set()).add(namespace)

        rows.append({
            "scan_id": hashlib.sha1(rel.encode()).hexdigest()[:12],
            "path": rel,
            "modality": args.modality,
            "patient_id": pid,
            "patient_key": hashlib.sha256(f"{namespace}/{pid}".encode()).hexdigest()[:12],
            "label": label,
            "source": args.source or args.root.name,
            "split": "",
            "patient_key_source": pid_source,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pos = sum(r["label"] for r in rows)
    n_pat = len({r["patient_key"] for r in rows})
    src_counts: dict[str, int] = {}
    for r in rows:
        src_counts[r["patient_key_source"]] = src_counts.get(r["patient_key_source"], 0) + 1

    print(f"wrote {args.out}  scans={len(rows)}  patients={n_pat}  "
          f"malignant={pos}  benign={len(rows) - pos}")
    print(f"images per patient: {len(rows) / max(n_pat, 1):.2f}")

    if src_counts.get("filename_unique"):
        print(f"[warn] {src_counts['filename_unique']} scans had no patient id and no slice "
              f"marker, so each file was treated as its own patient. If several files are "
              f"really the same person, fill a patient_id column -- otherwise the same "
              f"patient can land in both train and test.")
    grouped = sum(src_counts.get(k, 0) for k in
                  ("filename_slice_marker", "filename_series_marker"))
    if grouped:
        print(f"[info] {grouped} scans grouped into patients using filename "
              f"slice/series markers.")
    if n_pat == len(rows) and len(rows) > 50:
        print("[warn] every scan looks like a different patient. For CT slices this is "
              "unlikely; check whether your filenames encode a patient id.")

    collisions = {k: v for k, v in pid_classes.items() if len(v) > 1}
    if collisions:
        print(f"[warn] {len(collisions)} patient id(s) appear under more than one label "
              f"folder, e.g. {list(collisions)[:3]}")
        print("       I kept them separate (namespaced by folder), but verify these are "
              "really different people. If not, your labels conflict.")
    if skipped:
        print(f"[warn] skipped {len(skipped)} images with no inferable label, e.g. {skipped[:3]}")
    if pos == 0 or pos == len(rows):
        print("[fatal] only one class found. Evaluation is impossible; fix labels first.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
