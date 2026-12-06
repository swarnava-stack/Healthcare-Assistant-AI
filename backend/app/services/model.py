"""
Model loading and the abstain-or-report decision. Server-side only.

The one branch that defines this project:

    trust >= threshold  -> show a percentage, labelled "estimated risk"
    trust <  threshold  -> show NO percentage, say "inconclusive"

Never "improve" the demo by always showing a number.
"""
from __future__ import annotations

import os
from pathlib import Path

_state: dict = {"model": None, "scaler": None, "trust_threshold": 0.12,
                "feature_names": None, "meta": {}, "tried": False, "path": None,
                "centroid": None, "ood_limit": None, "classes": None,
                "model_kind": None, "cnn": None}

THREE_CLASS = ("normal", "benign", "malignant")


def load() -> dict:
    if _state["tried"]:
        return status()
    _state["tried"] = True

    _state["trust_threshold"] = float(os.environ.get("TRUST_THRESHOLD", "0.12"))

    path = os.environ.get("MODEL_PATH", "models/demo.joblib")
    p = Path(path)
    if not p.is_absolute():
        # Try, in order: the current working directory, the project root
        # (backend/..), then backend/ itself. Means `python dev.py` from the
        # project root and `cd backend && python run.py` both work.
        backend_dir = Path(__file__).resolve().parents[2]
        candidates = [Path.cwd() / p, backend_dir.parent / p, backend_dir / p]
        p = next((c for c in candidates if c.exists()), candidates[0])

    if not p.exists():
        return status()

    try:
        import joblib
        bundle = joblib.load(p)
    except Exception:  # noqa: BLE001
        return status()

    if isinstance(bundle, dict):
        _state["model"] = bundle.get("clf") or bundle.get("model")
        _state["scaler"] = bundle.get("scaler")
        _state["feature_names"] = bundle.get("feature_names")
        _state["meta"] = bundle.get("meta", {})
        _state["centroid"] = bundle.get("centroid")
        _state["ood_limit"] = bundle.get("ood_limit")
    else:
        _state["model"] = bundle
    _state["path"] = str(p)
    return status()


def status() -> dict:
    meta = _state["meta"] or {}
    return {
        "model_loaded": _state["model"] is not None,
        "is_demo": meta.get("kind") == "demo",
        "model_path": _state["path"],
        "n_features": len(_state["feature_names"]) if _state["feature_names"] else None,
        "trust_threshold": _state["trust_threshold"],
        "trained_on": meta.get("trained_on"),
    }


def _trust(p: float) -> float:
    """
    Margin-based confidence: how far the probability sits from the 0.5 boundary,
    normalised to 0..1. Not a calibrated probability -- it drives the
    report/abstain decision only.
    """
    return float(min(max(2.0 * abs(p - 0.5), 0.0), 1.0))


def decide(probability: float) -> dict:
    thr = _state["trust_threshold"]
    t = _trust(probability)

    if t < thr:
        return {
            "decision": "abstain",
            "risk_percent": None,
            "confidence_percent": round(t * 100, 1),
            "label": "Inconclusive",
            "predicted_class": None,
            "message": ("The model could not reach a confident conclusion on this "
                        "image. No percentage is shown. Please have a radiologist "
                        "review the scan."),
        }

    return {
        "decision": "report",
        "risk_percent": round(float(probability) * 100, 1),
        "confidence_percent": round(t * 100, 1),
        "label": "Estimated risk",
        "predicted_class": "malignant" if probability >= 0.5 else "benign",
        "message": ("Estimated risk from a research model. This is not a diagnosis "
                    "and staging is not assessed."),
    }


def predict_image(grey8) -> dict:
    """grey8: uint8 HxW image array, already loaded."""
    if _state["model"] is None:
        raise RuntimeError("model not loaded")

    section: dict = {}
    from image_features import N_FEATURES, extract_from_image
    x = extract_from_image(grey8)

    names = _state["feature_names"]
    if names is not None and x.size != len(names):
        raise ValueError(f"model expects {len(names)} features, got {x.size}")

    xin = x.reshape(1, -1)
    if _state["scaler"] is not None:
        xin = _state["scaler"].transform(xin)

    # Out-of-distribution check: an unfamiliar image must not get a confident
    # number. This is what stops a demo model from confidently scoring a real
    # X-ray it has never seen anything like.
    if _state["centroid"] is not None and _state["ood_limit"] is not None:
        import numpy as np
        d = float(np.linalg.norm(xin[0] - _state["centroid"]))
        if d > _state["ood_limit"]:
            result = {
                "decision": "abstain",
                "risk_percent": None,
                "confidence_percent": 0.0,
                "label": "Unfamiliar image",
                "predicted_class": None,
                "message": ("This image does not resemble the data this model was "
                            "trained on, so no risk score is given. This is the "
                            "intended behaviour: a model should not guess confidently "
                            "outside what it has seen."),
                "ood_distance": round(d, 2),
                "ood_limit": round(float(_state["ood_limit"]), 2),
                "model_info": {"is_demo": (_state["meta"] or {}).get("kind") == "demo",
                               "n_features": N_FEATURES},
            }
            return result

    p = float(_state["model"].predict_proba(xin)[0, 1])
    result = decide(p)
    result["model_info"] = {
        "is_demo": (_state["meta"] or {}).get("kind") == "demo",
        "n_features": N_FEATURES,
    }
    return result
