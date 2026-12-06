"""
Run the whole modelling chain on synthetic data -- no torch, no real images.

  python -m src.selftest

Purpose: prove manifest -> splits -> features(cache shape) -> model -> trust
are wired correctly before you point them at real scans. If this fails, the
bug is in the code. If it passes and real data fails, the bug is in your data.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

N_PATIENTS = 90
SCANS_PER_PATIENT = 2
D = 64


def make_fake_manifest(dst: Path, modality: str) -> Path:
    rng = np.random.default_rng(7)
    rows = []
    for pid in range(N_PATIENTS):
        label = int(pid % 3 == 0)  # ~33% positive
        for s in range(SCANS_PER_PATIENT):
            rows.append({
                "scan_id": f"{modality}{pid:03d}_{s}",
                "path": f"{modality}/{pid}/scan_{s}.dcm",
                "modality": modality,
                "patient_id": f"P{pid:03d}",
                "patient_key": f"{pid:012d}"[:12],
                "label": label,
                "source": "synthetic",
                "split": "",
                "patient_key_source": "dicom",
            })
    df = pd.DataFrame(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    return df


def make_fake_cache(dst: Path, manifest: Path) -> None:
    """embeddings that carry a real but noisy signal, so metrics are meaningful"""
    rng = np.random.default_rng(11)
    df = pd.read_csv(manifest, dtype={"patient_key": str, "scan_id": str})
    y = df.label.to_numpy()
    # Signal is deliberately imperfect: ~12% of scans have their signal reversed,
    # standing in for genuinely ambiguous / mislabelled cases. A real model gets
    # ~85-95% accuracy here, which means the trust layer has BOTH correct and
    # incorrect cases to learn from -- exactly the condition it must handle.
    shift = np.where(y[:, None] == 1, 0.85, -0.85)
    hard = rng.random(len(df)) < 0.12
    shift[hard] *= -1
    E = np.hstack([shift + rng.normal(0, 1.0, (len(df), 8)),
                   rng.normal(0, 1.0, (len(df), D - 8))]).astype(np.float32)

    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "embeddings.npy", E)
    df[["scan_id", "split", "label", "patient_key", "path", "modality"]].to_csv(
        dst / "index.csv", index=False)

    q = pd.DataFrame({
        "entropy": rng.uniform(2, 6, len(df)),
        "sharpness": rng.uniform(0.01, 0.2, len(df)),
        "mean_intensity": rng.uniform(0.2, 0.6, len(df)),
        "is_blank": 0.0, "is_clipped": 0.0,
        "h": 512, "w": 512, "slices": rng.integers(1, 4, len(df)),
    })
    q.to_csv(dst / "quality.csv", index=False)


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    r = subprocess.run([sys.executable, "-m", *cmd], capture_output=True, text=True)
    print(r.stdout.strip()[-1800:])
    if r.returncode != 0:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"[FAIL] {cmd[0]} exited {r.returncode}")


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for modality in ("ct", "cxr"):
            man = tmp / f"manifests/{modality}.csv"
            make_fake_manifest(man, modality)
            run(["src.splits", "--manifest", str(man), "--out", str(man)])

            cache = tmp / f"cache/{modality}"
            make_fake_cache(cache, man)
            run(["src.model", "--cache", str(cache), "--out", str(tmp / f"runs/{modality}_head")])
            run(["src.trust", "--cache", str(cache),
                 "--model", str(tmp / f"runs/{modality}_head"),
                 "--out", str(tmp / f"runs/{modality}_trust")])
            run(["src.figures", "--cache", str(cache),
                 "--model", str(tmp / f"runs/{modality}_head"),
                 "--trust", str(tmp / f"runs/{modality}_trust"),
                 "--out", str(tmp / f"reports/{modality}")])
    print("\n[PASS] synthetic pipeline ran end to end for ct and cxr")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
