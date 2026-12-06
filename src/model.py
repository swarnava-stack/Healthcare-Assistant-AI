"""
Model 1: your classifier head on frozen embeddings.

Deliberately small and fully inspectable. Trains in seconds on CPU, which is
what a few-day deadline requires. The report must call this a linear/MLP probe
on frozen features -- do not claim it is a fine-tuned CNN.

  python -m src.model --cache cache/ct --out runs/ct_head

Writes runs/ct_head/model.joblib and prints val/test metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_cache(cache: Path):
    E = np.load(cache / "embeddings.npy")
    idx = pd.read_csv(cache / "index.csv", dtype={"patient_key": str, "scan_id": str})
    q = pd.read_csv(cache / "quality.csv")
    if len(E) != len(idx) or len(idx) != len(q):
        raise SystemExit(f"[fatal] cache length mismatch: emb={len(E)} idx={len(idx)} q={len(q)}")
    X = np.nan_to_num(np.hstack([E, q.to_numpy(dtype=np.float32)]))
    return X, idx


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    X, idx = load_cache(args.cache)
    tr, va, te = [(idx.split == s).to_numpy() for s in ("train", "val", "test")]
    if tr.sum() == 0:
        raise SystemExit("[fatal] no train rows; run src/splits first")

    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=args.C, class_weight="balanced")
    clf.fit(sc.transform(X[tr]), idx.label[tr].to_numpy())

    args.out.mkdir(parents=True, exist_ok=True)
    import joblib
    # Record the exact feature count so the server rejects mismatched vectors
    # instead of silently producing a wrong prediction.
    feature_names = [f"f{i}" for i in range(X.shape[1])]
    joblib.dump({"scaler": sc, "clf": clf, "feature_names": feature_names},
                args.out / "model.joblib")
    (args.out / "feature_names.json").write_text(json.dumps(feature_names))

    metrics = {}
    for name, mask in (("train", tr), ("val", va), ("test", te)):
        if mask.sum() == 0:
            continue
        p = clf.predict_proba(sc.transform(X[mask]))
        y = idx.label[mask].to_numpy()
        row = {"n": int(mask.sum()), "pos_rate": float(y.mean())}
        if len(np.unique(y)) > 1:
            row["auc"] = float(roc_auc_score(y, p[:, 1]))
            row["brier"] = float(brier_score_loss(y, p[:, 1]))
            # sensitivity at 90% specificity
            from sklearn.metrics import roc_curve
            fpr, tpr, thr = roc_curve(y, p[:, 1])
            ok = np.where(fpr <= 0.10)[0]
            row["sens@90spec"] = float(tpr[ok].max()) if len(ok) else None
        metrics[name] = row
        print(f"{name:5s} {row}")

    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.save(args.out / "probs_all.npy", clf.predict_proba(sc.transform(X)))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
