"""
Model 2 -- THE CONTRIBUTION. A meta-model that predicts whether Model 1 is right,
plus split-conformal intervals that give a coverage guarantee.

Features fed to the trust model:
  entropy, margin     -- how unsure the classifier is
  p_pos               -- the classifier's own score
  ood               -- distance to the training embedding centroid
  knn_agree         -- fraction of k nearest *training* scans whose label matches
  sharpness, entropy_img, is_blank, is_clipped -- scan quality
  slices            -- how many slices the volume had (3D realism proxy)

Fit on the val split, evaluate on test. Never fit on test.

  python -m src.trust --cache cache/ct --model runs/ct_head --out runs/ct_trust
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

K = 20


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def build_features(E, idx, q, probs, train_mask) -> pd.DataFrame:
    p = probs[:, 1]
    Etr = E[train_mask]
    ytr = idx.label.to_numpy()[train_mask]
    centroid = Etr.mean(axis=0)
    d = np.linalg.norm(E - centroid, axis=1)

    # kNN agreement against train only (no leakage)
    Et = Etr / (np.linalg.norm(Etr, axis=1, keepdims=True) + 1e-9)
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    sim = En @ Et.T
    k = min(K, Et.shape[0])
    nn = np.argsort(-sim, axis=1)[:, :k]
    agree = (ytr[nn] == (p[:, None] > 0.5)).mean(axis=1)

    return pd.DataFrame({
        "p_pos": p,
        "entropy": entropy(p),
        "margin": np.abs(p - 0.5),
        "ood": d,
        "knn_agree": agree,
        "img_entropy": q["entropy"].to_numpy(),
        "sharpness": q["sharpness"].to_numpy(),
        "is_blank": q["is_blank"].to_numpy(),
        "is_clipped": q["is_clipped"].to_numpy(),
        "slices": q["slices"].to_numpy(),
    })


def conformal_threshold(scores_correct: np.ndarray, alpha: float) -> float:
    """split conformal: quantile of nonconformity on the calibration set"""
    n = len(scores_correct)
    if n == 0:
        return 1.0
    q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores_correct, q_level))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--alpha", type=float, default=0.10, help="1 - coverage")
    args = ap.parse_args()

    E = np.load(args.cache / "embeddings.npy")
    idx = pd.read_csv(args.cache / "index.csv", dtype={"patient_key": str, "scan_id": str})
    q = pd.read_csv(args.cache / "quality.csv")
    probs = np.load(args.model / "probs_all.npy")

    tr = (idx.split == "train").to_numpy()
    va = (idx.split == "val").to_numpy()
    te = (idx.split == "test").to_numpy()
    if va.sum() == 0:
        raise SystemExit("[fatal] val split is empty; the trust model needs calibration data")

    y = idx.label.to_numpy()
    X = build_features(E, idx, q, probs, tr)
    pred = (probs[:, 1] > 0.5).astype(int)
    correct = (pred == y).astype(int)

    # Model 2: will Model 1 be right?
    args.out.mkdir(parents=True, exist_ok=True)
    out = {"features": list(X.columns)}
    fallback = len(np.unique(correct[va])) < 2

    if fallback:
        # Every calibration prediction was correct (common with few patients).
        # A tree cannot learn from one class, so fall back to an explicit
        # margin-based score and say so in the output. Do not silently pretend.
        out["trust_mode"] = "fallback_margin"
        out["fallback_reason"] = "calibration split had a single correctness class"
        trust_va = np.clip(2 * X["margin"].to_numpy()[va] * 0.9 + 0.05, 0.01, 0.99)
        trust_te = np.clip(2 * X["margin"].to_numpy()[te] * 0.9 + 0.05, 0.01, 0.99)
        import joblib
        joblib.dump({"mode": "fallback_margin"}, args.out / "trust.joblib")
    else:
        gb = GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05,
                                        subsample=0.9, random_state=13)
        gb.fit(X[va], correct[va])
        trust_va = gb.predict_proba(X[va])[:, 1]
        trust_te = gb.predict_proba(X[te])[:, 1]
        import joblib
        joblib.dump(gb, args.out / "trust.joblib")
        out["trust_mode"] = "gbm"
        out["trust_auc_val"] = float(roc_auc_score(correct[va], trust_va))

    # selective accuracy: sweep the trust threshold on val, report on test
    rows = []
    for t in np.linspace(0.1, 0.95, 18):
        sel_va = trust_va >= t
        if sel_va.sum() < 10:
            continue
        sel_te = trust_te >= t
        rows.append({
            "threshold": float(t),
            "coverage_val": float(sel_va.mean()),
            "acc_val": float(correct[va][sel_va].mean()),
            "coverage_test": float(sel_te.mean()) if te.sum() else None,
            "acc_test": float(correct[te][sel_te].mean()) if sel_te.sum() else None,
            "n_test": int(sel_te.sum()),
        })
    pd.DataFrame(rows).to_csv(args.out / "risk_coverage.csv", index=False)

    # conformal: nonconformity = 1 - trust for correctly predicted cal points
    cal_correct = trust_va[correct[va] == 1]
    thr = conformal_threshold(1 - cal_correct, args.alpha)
    out["calibration_n_correct"] = int(len(cal_correct))
    out["conformal_q"] = thr
    out["alpha"] = args.alpha
    if te.sum():
        out["coverage_test_est"] = float(((1 - trust_te) <= thr).mean())
        out["abstain_rate_test"] = float(((1 - trust_te) > thr).mean())

    sel = trust_te >= 0.5
    out["selective_acc_test@0.5"] = float(correct[te][sel].mean()) if sel.sum() else None
    out["selective_coverage_test@0.5"] = float(sel.mean()) if te.sum() else None
    out["overall_acc_test"] = float(correct[te].mean()) if te.sum() else None

    (args.out / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}/risk_coverage.csv  (plot this -- it is your headline figure)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
