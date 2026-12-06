"""
Look at your files and tell you what they actually are, before you train on a
wrong assumption.

    python -m src.inspect_data --root data/ct
    python -m src.inspect_data --root data/ct --sample 30

Reports, per file: extension, size, image dimensions, colour depth, and whether
the pixel values look like a real CT (Hounsfield units, including negative air
values) or an already-rendered X-ray / screenshot.

Why this matters: applying CT windowing to an 8-bit chest X-ray crushes the
contrast and your model learns almost nothing. It fails quietly -- accuracy just
comes out bad -- so it is worth two minutes to check first.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

IMG_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def describe(path: Path) -> dict:
    info: dict = {"path": str(path), "ext": path.suffix.lower(),
                  "kb": path.stat().st_size / 1024}
    ext = path.suffix.lower()

    if ext in {".dcm", ".dicom"}:
        try:
            import pydicom
        except ImportError:
            info["error"] = "pydicom not installed"
            return info
        try:
            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            info["dtype"] = str(ds.pixel_array.dtype)
            info["shape"] = arr.shape
            slope = float(getattr(ds, "RescaleSlope", 1) or 1)
            inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
            hu = arr * slope + inter
            info["min"] = float(hu.min())
            info["max"] = float(hu.max())
            info["has_negatives"] = bool(hu.min() < -200)
            info["range"] = float(np.ptp(hu))
            info["kind"] = ("ct-like" if info["has_negatives"] and info["range"] > 1000
                            else "rendered-like")
            info["slices"] = arr.shape[0] if arr.ndim == 3 else 1
            info["modality_tag"] = getattr(ds, "Modality", None)
            info["patient_id_present"] = bool(getattr(ds, "PatientID", None))
        except Exception as e:  # noqa: BLE001
            info["error"] = type(e).__name__
        return info

    try:
        from PIL import Image
        im = Image.open(path)
        info["shape"] = im.size  # (w, h)
        info["mode"] = im.mode
        a = np.asarray(im.convert("L"), dtype=np.uint8)
        info["min"] = int(a.min())
        info["max"] = int(a.max())
        info["mean"] = round(float(a.mean()), 1)
        info["entropy_ok"] = bool(a.std() > 5)
        info["kind"] = "rendered-like"
    except Exception as e:  # noqa: BLE001
        info["error"] = type(e).__name__
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--sample", type=int, default=12, help="how many files to detail")
    args = ap.parse_args()

    if not args.root.exists():
        print(f"[fatal] not found: {args.root}", file=sys.stderr)
        return 1

    files = [p for p in sorted(args.root.rglob("*"))
             if p.is_file() and p.suffix.lower() in IMG_SUFFIXES]
    if not files:
        print(f"[fatal] no images under {args.root}", file=sys.stderr)
        return 1

    print(f"{len(files)} image files under {args.root}\n")
    print("by extension:", dict(Counter(f.suffix.lower() for f in files)))

    sizes = Counter(round(f.stat().st_size / 1024) for f in files)
    tiny = [f for f in files if f.stat().st_size < 1024]
    if tiny:
        print(f"\n[warn] {len(tiny)} file(s) smaller than 1 KB -- probably not real images.")
        print(f"       e.g. {[t.name for t in tiny[:3]]}")

    print(f"\n--- details ({min(args.sample, len(files))} sampled) ---")
    kinds: Counter = Counter()
    errors: Counter = Counter()
    dims: Counter = Counter()
    no_patient_tag = 0
    examined = 0

    step = max(1, len(files) // max(args.sample, 1))
    for f in files[::step][: args.sample]:
        d = describe(f)
        examined += 1
        if "error" in d:
            errors[d["error"]] += 1
            print(f"  {f.name[:44]:46s} ERROR {d['error']}")
            continue
        kinds[d.get("kind", "?")] += 1
        dims[str(d.get("shape"))] += 1
        if d.get("modality_tag") or d.get("patient_id_present") is False:
            if not d.get("patient_id_present"):
                no_patient_tag += 1
        print(f"  {f.name[:44]:46s} {d.get('kind',''):14s} "
              f"shape={d.get('shape')} range={d.get('min')}..{d.get('max')}")

    print("\n--- verdict ---")
    print("kinds:", dict(kinds))
    print("sizes:", dict(dims.most_common(4)))
    if errors:
        print("errors:", dict(errors))

    if kinds.get("rendered-like", 0) > kinds.get("ct-like", 0):
        print("\n[important] most sampled files look RENDERED (8-bit style), not raw CT.")
        print("            If these are chest X-rays, use --modality cxr, not ct.")
        print("            The pipeline now detects this automatically, but the manifest")
        print("            column should match reality.")
    if len(dims) > 1:
        print(f"\n[note] {len(dims)} different image shapes found. The feature extractor")
        print("       resizes everything, so this is fine, but mention it in your report.")
    if no_patient_tag:
        print(f"\n[note] {no_patient_tag}/{examined} DICOM files had no PatientID, so")
        print("       patient-level splitting will fall back to filenames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
