"""
Your headline figures. Run after src.trust.

  python -m src.figures --cache cache/ct --model runs/ct_head --trust runs/ct_trust --out reports/ct

Produces:
  risk_coverage.png   coverage vs selective accuracy  <- the contribution
  calibration.png     reliability curve + Brier score
  confusion.png       test-set confusion matrix
Also writes reports/ct/summary.md with the numbers already in prose, so the
write-up can be drafted from a real result instead of memory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() == 0:
            continue
        xs.append(p[m].mean())
        ys.append(y[m].mean())
        ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--trust", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    idx = pd.read_csv(args.cache / "index.csv", dtype={"patient_key": str, "scan_id": str})
    probs = np.load(args.model / "probs_all.npy")
    p = probs[:, 1]
    y = idx.label.to_numpy()
    te = (idx.split == "test").to_numpy()
    if te.sum() == 0:
        raise SystemExit("[fatal] no test rows")

    # --- risk-coverage (from trust) ---
    rc_path = args.trust / "risk_coverage.csv"
    if rc_path.exists():
        rc = pd.read_csv(rc_path)
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(rc.coverage_test, rc.acc_test, "o-", color="#0f766e", label="test")
        ax.plot(rc.coverage_val, rc.acc_val, "s--", color="#a3a3a3", alpha=.7, label="val (calibration)")
        ax.set_xlabel("coverage (fraction of scans the system reports)")
        ax.set_ylabel("selective accuracy")
        ax.set_title("Risk–coverage: accuracy vs how often we answer")
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out / "risk_coverage.png", dpi=160)
        plt.close(fig)

    # --- calibration ---
    xs, ys, ns = reliability(y[te], p[te])
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="#a3a3a3", label="perfect")
    ax.plot(xs, ys, "o-", color="#b45309", label="model")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed malignant fraction")
    ax.set_title("Calibration (test set)")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / "calibration.png", dpi=160)
    plt.close(fig)

    # --- confusion ---
    pred = (p[te] > 0.5).astype(int)
    cm = confusion_matrix(y[te], pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["benign", "malignant"])
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title("Test confusion matrix @0.5")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(args.out / "confusion.png", dpi=160)
    plt.close(fig)

    # --- summary.md ---
    auc = float(roc_auc_score(y[te], p[te])) if len(np.unique(y[te])) > 1 else float("nan")
    rec = (y[te] == 1).sum()
    line = [
        "# Result summary (auto-generated)", "",
        f"- test scans: {int(te.sum())}  (malignant {int(rec)}, benign {int((y[te]==0).sum())})",
        f"- AUC (test): {auc:.3f}",
        f"- accuracy @0.5 (test): {(pred == y[te]).mean():.3f}",
        f"- predicted malignant rate: {pred.mean():.3f}  vs actual {y[te].mean():.3f}",
    ]
    ts = args.trust / "summary.json"
    if ts.exists():
        s = json.loads(ts.read_text())
        line += ["", "## Trust layer", ""]
        for k in ("trust_auc_val", "alpha", "conformal_q", "coverage_test_est",
                  "abstain_rate_test", "selective_acc_test@0.5",
                  "selective_coverage_test@0.5", "overall_acc_test"):
            if k in s and s[k] is not None:
                v = s[k]
                line.append(f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}")
    line += ["", "Figures: risk_coverage.png, calibration.png, confusion.png", "",
             "Remember to state in the write-up that the classifier is a probe on",
             "frozen pretrained features, and that staging is out of scope."]
    (args.out / "summary.md").write_text("\n".join(line))
    print("\n".join(line))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
