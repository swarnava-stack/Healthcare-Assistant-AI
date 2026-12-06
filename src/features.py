"""
Turn a scan into (a) a frozen-encoder embedding and (b) cheap "trust features".

Embeddings come from a pretrained ImageNet backbone. That is the baseline, not
the contribution: the contribution is the trust layer + conformal wrapper on
top of it.

  python -m src.features --manifest manifests/ct_split.csv --out cache/ct

Writes:
  cache/ct/embeddings.npy    float32 [N, D]
  cache/ct/index.csv         scan_id, split, label, patient_key, modality, confidence-free metadata
  cache/ct/quality.csv       per-scan image quality signals computed at extract time

CT volumes: a .dcm series is collapsed to 3 representative axial slices
(lung-windowed) because 3D fine-tuning is not feasible in the time available.
A slice-count > 1 is recorded so eval can report it honestly.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm"}


def _window_ct(arr: np.ndarray, lo: int = -1350, hi: int = 150) -> np.ndarray:
    """lung window, from Hounsfield units to 0..255"""
    a = arr.astype(np.float32)
    a = np.clip(a, lo, hi)
    return ((a - lo) / (hi - lo) * 255.0).astype(np.uint8)


def load_image(path: Path) -> tuple[np.ndarray, dict]:
    """returns grayscale uint8 HxW and quality metadata"""
    meta = {"source": path.suffix.lower(), "slices": 1, "modality_guess": "cxr"}
    if path.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom
        ds = pydicom.dcmread(str(path), force=True)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
        raw = arr.copy()
        arr = arr * slope + inter
        if arr.ndim == 3:  # multi-frame: pick slices nearest the middle
            meta["slices"] = arr.shape[0]
            idx = [max(0, arr.shape[0] // 2 - 1), arr.shape[0] // 2, min(arr.shape[0] - 1, arr.shape[0] // 2 + 1)]
            arr = arr[idx[-1]]

        # Hounsfield windowing is only valid for real CT. Applying it to an
        # 8-bit-style image crushes all contrast into a narrow grey band.
        # Heuristic: true CT has negative values (air ~ -1000) and a wide range.
        looks_like_ct = (arr.min() < -200) and (float(np.ptp(arr)) > 1000)
        meta["modality_guess"] = "ct" if looks_like_ct else "cxr"
        if looks_like_ct:
            arr = _window_ct(arr)
        else:
            # already display-ready; just normalise to 0..255
            if raw.dtype == np.uint8:
                arr = raw.astype(np.uint8)
            else:
                lo, hi = float(arr.min()), float(arr.max())
                arr = (((arr - lo) / max(hi - lo, 1e-6)) * 255.0).astype(np.uint8)
    else:
        im = Image.open(path).convert("L")
        arr = np.asarray(im, dtype=np.uint8)
    return arr, meta


def quality_signals(gray: np.ndarray) -> dict:
    """cheap, explainable signals a human can defend in a viva"""
    f = gray.astype(np.float32) / 255.0
    hist = np.histogram(f, bins=32, range=(0, 1))[0].astype(np.float64)
    hist /= max(hist.sum(), 1)
    entropy = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    # Laplacian variance via simple 4-neighbour difference (no cv2 dependency)
    gx = np.abs(np.diff(f, axis=1)).mean()
    gy = np.abs(np.diff(f, axis=0)).mean()
    sharp = float(gx + gy)
    mean = float(f.mean())
    return {
        "entropy": entropy,
        "sharpness": sharp,
        "mean_intensity": mean,
        "is_blank": float(f.std() < 0.02),
        "is_clipped": float((f <= 0.01).mean() + (f >= 0.99).mean() > 0.8),
        "h": gray.shape[0],
        "w": gray.shape[1],
        "slices": 1,
    }


def build_encoder(device: str):
    import torch
    from torch import nn
    from torchvision.models import resnet18, ResNet18_Weights
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    m.eval().to(device)
    weights = ResNet18_Weights.IMAGENET1K_V1.transforms()
    return m, weights


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=Path("."), help="prefix for relative paths")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device={device}")

    df = pd.read_csv(args.manifest)
    if args.limit:
        df = df.head(args.limit)

    enc, tf = build_encoder(device)
    args.out.mkdir(parents=True, exist_ok=True)

    embs, index, quals, failed = [], [], [], []
    for i, row in enumerate(df.itertuples()):
        p = args.root / row.path
        try:
            gray, meta = load_image(p)
        except Exception as e:  # noqa: BLE001
            failed.append((row.path, repr(e)))
            continue
        q = quality_signals(gray)
        q["slices"] = meta.get("slices", 1)
        tensor = tf(Image.fromarray(gray).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            v = enc(tensor).squeeze(0).cpu().numpy()
        embs.append(v.astype(np.float32))
        index.append({"scan_id": row.scan_id, "split": row.split, "label": int(row.label),
                      "patient_key": row.patient_key, "path": row.path,
                      "modality": row.modality,
                      "modality_guess": meta.get("modality_guess", ""),
                      "triage": "pending"})
        quals.append(q)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(df)}")

    if not embs:
        raise SystemExit("[fatal] no images could be read; check --root and pydicom install")

    E = np.vstack(embs)
    np.save(args.out / "embeddings.npy", E)
    pd.DataFrame(index).to_csv(args.out / "index.csv", index=False)
    pd.DataFrame(quals).to_csv(args.out / "quality.csv", index=False)

    print(f"wrote {args.out}  N={len(E)}  D={E.shape[1]}")
    if failed:
        print(f"[warn] {len(failed)} unreadable files, e.g. {failed[:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
