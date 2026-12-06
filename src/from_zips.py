"""
Unpack your ZIP files into the folder layout the rest of the pipeline expects.

Case A -- the two ZIPs are the two CLASSES (most common):
    malignant.zip  +  benign.zip

    python -m src.from_zips --mode class --zip malignant.zip --zip benign.zip --out data/ct

    Result:
    data/ct/malignant/...   -> label 1
    data/ct/benign/...      -> label 0

    Then `src.manifest` reads the labels from the folder names and you never
    have to type a label by hand.

Case B -- the two ZIPs are the two MODALITIES (CT and X-rays):
    ct.zip  +  xray.zip

    python -m src.from_zips --mode modality --zip ct.zip --zip xray.zip --out data

    Result:
    data/ct/unlabelled/...
    data/cxr/unlabelled/...

    ...which has NO labels, so you must use src.make_labels afterwards.
    This script will tell you so.

Case C -- ZIP names say nothing:
    python -m src.from_zips --zip a.zip --zip b.zip --out data/ct

    Files are unpacked and the script prints what it found so you can rename
    the folders yourself.

Safety: entries that try to escape the target folder (../) are skipped, and the
same filename appearing in both ZIPs is reported because it usually means the
two archives overlap -- which would leak one patient into both classes.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

IMG_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

POS_WORDS = ("malig", "cancer", "tumour", "tumor", "positive", "pos")
NEG_WORDS = ("benign", "normal", "negative", "neg", "healthy")
CT_WORDS = ("ct", "computed")
CXR_WORDS = ("xray", "x-ray", "x_ray", "chest", "cxr", "radiograph")


def classify_name(name: str) -> tuple[str | None, str | None]:
    """returns (label_folder, modality) guessed from a zip/folder name"""
    low = name.lower()
    label = None
    modality = None

    if "non-malig" in low or "nonmalig" in low:
        label = "benign"
    elif any(w in low for w in NEG_WORDS):
        label = "benign"
    elif any(w in low for w in POS_WORDS):
        label = "malignant"

    # modality: check the more specific CXR words first, since 'ct' is short
    # and appears inside unrelated names.
    if any(w in low for w in CXR_WORDS):
        modality = "cxr"
    elif any(w in low for w in CT_WORDS):
        modality = "ct"

    return label, modality


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> tuple[int, int, int]:
    """extract only image files, flattening directories. returns (kept, skipped, unsafe)"""
    kept = skipped = unsafe = 0
    dest.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()

    for info in zf.infolist():
        if info.is_dir():
            continue
        raw = info.filename.replace("\\", "/")
        pp = PurePosixPath(raw)

        # guard against path traversal and absolute paths
        if raw.startswith("/") or ".." in pp.parts:
            unsafe += 1
            continue

        if pp.suffix.lower() not in IMG_SUFFIXES:
            # macOS zips contain __MACOSX resource forks and .DS_Store
            skipped += 1
            continue

        # flatten: keep only the filename. Two files with the same name in
        # different subfolders would otherwise silently overwrite each other.
        fname = pp.name
        if fname in seen:
            stem, suffix = pp.stem, pp.suffix
            n = 2
            while f"{stem}_{n}{suffix}" in seen:
                n += 1
            fname = f"{stem}_{n}{suffix}"
        seen.add(fname)

        try:
            with zf.open(info) as src, (dest / fname).open("wb") as out:
                out.write(src.read())
            kept += 1
        except Exception:  # noqa: BLE001  encrypted or corrupt member
            skipped += 1
    return kept, skipped, unsafe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="append", required=True, type=Path,
                    help="repeat for each archive")
    ap.add_argument("--out", required=True, type=Path, help="where to unpack")
    ap.add_argument("--mode", choices=["auto", "class", "modality"], default="auto")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args()

    zips = [z for z in args.zip]
    for z in zips:
        if not z.exists():
            print(f"[fatal] zip not found: {z}", file=sys.stderr)
            return 1
        if not zipfile.is_zipfile(z):
            print(f"[fatal] not a valid zip: {z}", file=sys.stderr)
            return 1

    guesses = [(z, *classify_name(z.stem)) for z in zips]
    labels = [g[1] for g in guesses]
    modalities = [g[2] for g in guesses]

    mode = args.mode
    if mode == "auto":
        if all(labels) and len(set(labels)) == 2:
            mode = "class"
        elif all(modalities) and len(set(modalities)) == 2:
            mode = "modality"
        else:
            mode = "plain"

    print(f"mode: {mode}")
    for z, lab, mod in guesses:
        print(f"  {z.name:30s} label={lab or '-':10s} modality={mod or '-'}")

    if mode == "class" and len(set(labels)) != 2:
        print("\n[fatal] --mode class needs two zips with different classes in their "
              "names (one malignant-ish, one benign-ish).", file=sys.stderr)
        print("        Rename the zips, or use --mode plain and label by hand.", file=sys.stderr)
        return 1

    if args.dry_run:
        for z, lab, mod in guesses:
            with zipfile.ZipFile(z) as zf:
                n = sum(1 for i in zf.infolist()
                        if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in IMG_SUFFIXES)
            print(f"  {z.name}: {n} image files")
        print("\n(dry run: nothing written)")
        return 0

    totals: Counter = Counter()
    all_names: Counter = Counter()
    problems: list[str] = []

    for z, lab, mod in guesses:
        if mode == "class":
            dest = args.out / lab
        elif mode == "modality":
            dest = args.out / mod / "unlabelled"
        else:
            dest = args.out / z.stem

        with zipfile.ZipFile(z) as zf:
            names = {PurePosixPath(i.filename.replace("\\", "/")).name
                     for i in zf.infolist()
                     if not i.is_dir()
                     and PurePosixPath(i.filename).suffix.lower() in IMG_SUFFIXES}
            kept, skipped, unsafe = safe_extract(zf, dest)

        all_names.update(names)
        totals[str(dest)] = kept
        print(f"\n{z.name} -> {dest}")
        print(f"  extracted {kept} images, skipped {skipped} non-images", end="")
        print(f", refused {unsafe} unsafe paths" if unsafe else "")
        if kept == 0:
            problems.append(f"{z.name}: no images extracted (are the files inside nested zips?)")

    print("\n--- summary ---")
    for dest, n in totals.items():
        print(f"{n:6d}  {dest}")

    dupes = [n for n, c in all_names.items() if c > 1]
    if dupes:
        print(f"\n[warn] {len(dupes)} filename(s) appear in BOTH zips, e.g. {dupes[:3]}")
        print("       Often harmless (both archives may contain '1.png'). But if the")
        print("       archives are two versions of the same collection, a scan could")
        print("       be in both classes -- check a couple by eye.")
    if empty_dirs:
        problems.append(f"no images extracted into: {empty_dirs}")

    print()
    if mode == "class":
        print("[ok] folders are named by class, so labels come for free. Next:")
        print(f"  python -m src.manifest --root {args.out} --modality ct --out manifests/ct.csv")
    elif mode == "modality":
        print("[note] the zips look like two modalities, not two classes, so there are")
        print("       NO labels yet. Build the labels sheet next:")
        print(f"  python -m src.make_labels --root {args.out}/ct --out labels/ct.csv")
    else:
        print("[note] I could not tell what the zips represent, so there are no labels.")
        print("       Either rename the folders to malignant/ and benign/ inside")
        print(f"       {args.out}, or make a labels sheet:")
        print(f"  python -m src.make_labels --root {args.out} --out labels/ct.csv")

    if problems:
        print("\n[review]")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
