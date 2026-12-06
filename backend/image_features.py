"""
Image -> feature vector. No torch, no deep learning, no 500MB download.

This is a deliberate baseline: resize to 32x32 greyscale (1024 values) plus a
handful of statistics a human can explain in a viva. It runs in milliseconds,
works on PNG and DICOM, and is honest about what it is.

The same function is used by:
  * backend/app/routes.py        -- when a user uploads a scan
  * src/make_demo_model.py       -- to train the bundled demo model

Because both sides call this exact code, the feature order can never drift
out of sync. That is the bug that silently ruins ML demos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SIDE = 32
N_PIXELS = SIDE * SIDE
N_STATS = 8
N_FEATURES = N_PIXELS + N_STATS


def _load_grey(path: str | Path) -> tuple[np.ndarray, dict]:
    """returns uint8 HxW and metadata; handles DICOM and ordinary images"""
    p = Path(path)
    meta = {"modality": "cxr", "slices": 1}

    if p.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom
        ds = pydicom.dcmread(str(p), force=True)
        arr = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
        hu = arr * slope + inter

        if hu.ndim == 3:  # multi-frame volume: take the middle slice
            meta["slices"] = int(hu.shape[0])
            hu = hu[hu.shape[0] // 2]

        # Real CT has air around -1000 HU. Applying lung windowing only when
        # that is true prevents crushing the contrast of an 8-bit image.
        is_ct = hu.min() < -200 and float(np.ptp(hu)) > 1000
        meta["modality"] = "ct" if is_ct else "cxr"
        if is_ct:
            lo, hi = -1350.0, 150.0
            g = (np.clip(hu, lo, hi) - lo) / (hi - lo) * 255.0
        else:
            lo, hi = float(hu.min()), float(hu.max())
            g = (hu - lo) / max(hi - lo, 1e-6) * 255.0
        return g.astype(np.uint8), meta

    from PIL import Image
    im = Image.open(p)
    if im.mode in ("I;16", "I"):
        a = np.asarray(im, dtype=np.float32)
        lo, hi = float(a.min()), float(a.max())
        return (((a - lo) / max(hi - lo, 1e-6)) * 255.0).astype(np.uint8), meta
    return np.asarray(im.convert("L"), dtype=np.uint8), meta


def _stats(g: np.ndarray) -> np.ndarray:
    f = g.astype(np.float32) / 255.0
    hist = np.histogram(f, bins=32, range=(0.0, 1.0))[0].astype(np.float64)
    hist /= max(hist.sum(), 1.0)
    nz = hist[hist > 0]
    entropy = float(-(nz * np.log2(nz)).sum()) / 5.0  # normalised to ~0..1
    gx = float(np.abs(np.diff(f, axis=1)).mean()) if f.shape[1] > 1 else 0.0
    gy = float(np.abs(np.diff(f, axis=0)).mean()) if f.shape[0] > 1 else 0.0
    dark = float((f <= 0.02).mean())
    bright = float((f >= 0.98).mean())
    h, w = f.shape[:2]
    return np.array([
        float(f.mean()), float(f.std()), entropy,
        gx + gy, dark, bright, h / 1024.0, w / 1024.0,
    ], dtype=np.float32)


def extract_from_image(g: np.ndarray) -> np.ndarray:
    """g: uint8 HxW -> float32 feature vector of length N_FEATURES"""
    from PIL import Image
    resized = np.asarray(
        Image.fromarray(g).resize((SIDE, SIDE), Image.BILINEAR), dtype=np.float32
    ) / 255.0
    return np.concatenate([resized.reshape(-1), _stats(g)]).astype(np.float32)


def extract(path: str | Path) -> tuple[np.ndarray, dict]:
    g, meta = _load_grey(path)
    return extract_from_image(g), meta
