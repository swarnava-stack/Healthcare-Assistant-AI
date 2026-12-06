"""
Train the bundled demo model so the app works on first launch.

    python -m src.make_demo_model --out models/demo.joblib

It generates synthetic "chest-like" images, extracts the SAME features the
server uses, and fits a small logistic regression. The result is a real model
artefact with the right shape -- not a stub that returns a constant.

It is NOT trained on patient data. The API labels it as a demo, and the UI
shows a banner. Replace it by pointing MODEL_PATH at your own artefact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from image_features import N_FEATURES, extract_from_image  # noqa: E402


def synth_lung(rng: np.random.Generator, malignant: bool) -> np.ndarray:
    """draw a crude chest-shaped image; 'malignant' adds a bright blob"""
    h, w = 160, 160
    img = np.full((h, w), 40.0, dtype=np.float32)
    # body ellipse
    yy, xx = np.mgrid[0:h, 0:w]
    body = ((xx - w / 2) / (w * 0.40)) ** 2 + ((yy - h / 2) / (h * 0.46)) ** 2 <= 1
    img[body] = 130.0
    # two dark lungs
    for cx in (w * 0.35, w * 0.65):
        lung = ((xx - cx) / (w * 0.15)) ** 2 + ((yy - h * 0.48) / (h * 0.26)) ** 2 <= 1
        img[lung] = 55.0
    # spine
    img[:, int(w * 0.47):int(w * 0.53)] = 190.0

    if malignant:
        cx = rng.uniform(w * 0.30, w * 0.70)
        cy = rng.uniform(h * 0.35, h * 0.65)
        r = rng.uniform(5, 9)
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r
        # deliberately subtle: only slightly brighter than the lung. A trivially
        # separable demo would score ~0.99 and teach the wrong lesson.
        img[blob] = rng.uniform(95, 125)

    img += rng.normal(0, 12, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("models/demo.joblib"))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(args.seed)
    X, y = [], []
    for i in range(args.n):
        cls = int(i % 2 == 0)
        X.append(extract_from_image(synth_lung(rng, bool(cls))))
        y.append(cls)
    X = np.vstack(X)
    y = np.asarray(y)

    order = rng.permutation(len(y))
    X, y = X[order], y[order]
    cut = int(len(y) * 0.8)

    scaler = StandardScaler().fit(X[:cut])
    clf = LogisticRegression(max_iter=1000, C=0.5).fit(scaler.transform(X[:cut]), y[:cut])

    acc = float(clf.score(scaler.transform(X[cut:]), y[cut:]))
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y[cut:], clf.predict_proba(scaler.transform(X[cut:]))[:, 1]))

    assert X.shape[1] == N_FEATURES, f"feature mismatch {X.shape[1]} != {N_FEATURES}"

    # --- out-of-distribution guard -------------------------------------
    # A model trained on synthetic drawings must NOT confidently score a real
    # chest X-ray. We record the distribution of distances from the training
    # centroid; at inference, anything far outside that range is abstained.
    Z = scaler.transform(X[:cut])
    centroid = Z.mean(axis=0)
    d_train = np.linalg.norm(Z - centroid, axis=1)
    ood_limit = float(np.quantile(d_train, 0.995) * 1.15)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({
        "clf": clf,
        "scaler": scaler,
        "feature_names": [f"f{i}" for i in range(N_FEATURES)],
        "centroid": centroid,
        "ood_limit": ood_limit,
        "meta": {
            "kind": "demo",
            "trained_on": "synthetic images (NOT patient data)",
            "n_features": N_FEATURES,
            "holdout_accuracy": round(acc, 3),
            "holdout_auc": round(auc, 3),
            "ood_limit": round(ood_limit, 3),
        },
    }, args.out)

    (args.out.parent / "demo_metrics.json").write_text(
        json.dumps({"accuracy": acc, "auc": auc, "n": args.n}, indent=2))
    print(f"wrote {args.out}  n={args.n}  holdout acc={acc:.3f}  auc={auc:.3f}")
    print("NOTE: synthetic data. Replace with a real artefact for your report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
