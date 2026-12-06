"""
API routes. Four endpoints, nothing more.

  GET  /api/health        what loaded (no auth) -- use this to debug
  GET  /api/me            who am I
  POST /api/scan          upload an image -> risk % or abstain
  POST /api/chat          ask a health question
  GET  /api/admin/scans   admin only, aggregate rows only
"""
from __future__ import annotations

import tempfile
import io
import os
import uuid
from pathlib import Path

from flask import Blueprint, current_app, g, jsonify, request
from werkzeug.utils import secure_filename

from . import auth, db
from .auth import require_admin, require_user
from .services import chat as chat_svc
from .services import model as model_svc
from .services import rag as rag_svc
from .services import triage as triage_svc

bp = Blueprint("api", __name__, url_prefix="/api")

_RULES = Path(__file__).resolve().parent / "services" / "triage_rules.yaml"
triage_svc.load(str(_RULES))
model_svc.load()

ALLOWED = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MAX_BYTES = 25 * 1024 * 1024


@bp.get("/health")
def health():
    return jsonify({
        "ok": True,
        "demo_mode": auth.is_demo(),
        "model": model_svc.status(),
        "chat": {"llm_key_present": chat_svc.has_key()},
        **db.status(),
    })


@bp.get("/me")
@require_user
def me():
    return jsonify({"user_id": g.user_id, "role": g.role,
                    "demo_mode": auth.is_demo(),
                    "model": model_svc.status(),
                    "chat_online": chat_svc.has_key()})


@bp.post("/scan")
@require_user
def scan():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"error": "no file uploaded"}), 400

    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED:
        return jsonify({"error": f"unsupported file type '{ext}'. "
                                 f"Allowed: {', '.join(sorted(ALLOWED))}"}), 400

    raw = f.read()
    if len(raw) > MAX_BYTES:
        return jsonify({"error": "file too large (max 25 MB)"}), 413
    if not raw:
        return jsonify({"error": "file is empty"}), 400

    try:
        from image_features import _load_grey, extract_from_image
        import numpy as np
        from PIL import Image

        # write to a temp file because pydicom needs a path
               # Write to a temporary file because pydicom needs a path.
        with tempfile.NamedTemporaryFile(
            prefix="upload-",
            suffix=ext,
            delete=False
        ) as tmp_file:
            tmp_file.write(raw)
            tmp = Path(tmp_file.name)

        try:
            grey, meta = _load_grey(tmp)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

        if grey.size == 0:
            return jsonify({"error": "image has no pixels"}), 400

    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"could not read that image ({type(e).__name__}). "
                                 "Is it a valid DICOM or image file?"}), 400

    if model_svc.status()["model_loaded"]:
        try:
            result = model_svc.predict_image(grey)
        except Exception as e:
            return jsonify({
                "error": f"model failed: {type(e).__name__}"
            }), 500
    else:
        result = {
            "decision": "abstain",
            "risk_percent": None,
            "confidence_percent": 0.0,
            "label": "Not scored",
            "predicted_class": None,
            "message": "No model is loaded on the server. Run: "
                       "python -m src.make_demo_model",
        }

    scan_id = uuid.uuid4().hex

    result.update({
        "scan_id": scan_id,
        "modality_detected": meta.get("modality"),
        "slices": meta.get("slices", 1)
    })

    scan_id = uuid.uuid4().hex
    result.update({"scan_id": scan_id, "modality_detected": meta.get("modality"),
                   "slices": meta.get("slices", 1)})

    if db.configured():
        try:
            db.service().table("scans").insert({
                "id": scan_id, "user_id": g.user_id,
                "status": "done",
                "probability": result.get("risk_percent"),
                "confidence_score": result.get("confidence_percent"),
                "decision": result["decision"],
                "model_version": "demo-v1" if result.get("model_info", {}).get("is_demo") else "custom",
            }).execute()
        except Exception:  # noqa: BLE001
            pass  # never fail a prediction because logging failed

    return jsonify(result)


@bp.post("/chat")
@require_user
def chat():
    body = request.get_json(silent=True) or {}
    question = str(body.get("message", "")).strip()
    if not question:
        return jsonify({"error": "message is required"}), 400
    if len(question) > 4000:
        return jsonify({"error": "message too long (max 4000 characters)"}), 413

    tri = triage_svc.assess(
        age=body.get("age"),
        symptoms=body.get("symptoms") or [question],
        duration_days=body.get("duration_days"),
        temperature_c=body.get("temperature_c"),
    )
    result = chat_svc.answer(question, body.get("history"), tri)
    return jsonify({
        "triage": {"urgent": tri.urgent, "level": tri.level, "reasons": tri.reasons},
        **result,
    })


@bp.get("/admin/scans")
@require_admin
def admin_scans():
    if not db.configured():
        return jsonify({"count": 0, "scans": [],
                        "note": "Supabase not configured, so nothing is stored."})
    try:
        rows = (db.service().table("scans")
                .select("id,status,probability,confidence_score,decision,model_version,created_at")
                .order("created_at", desc=True).limit(100).execute().data)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"query failed: {type(e).__name__}"}), 500
    return jsonify({"count": len(rows), "scans": rows})


@bp.post("/admin/documents")
@require_admin
def admin_upload_document():
    if not db.configured():
        return jsonify({"error": "Supabase is not configured"}), 503

    f = request.files.get("file")

    if f is None or not f.filename:
        return jsonify({"error": "No PDF uploaded"}), 400

    name = secure_filename(f.filename)

    if not name or Path(name).suffix.lower() != ".pdf":
        return jsonify({"error": "Only PDF files are allowed"}), 400

    raw = f.read(MAX_BYTES + 1)

    if len(raw) > MAX_BYTES:
        return jsonify({"error": "File too large (max 25 MB)"}), 413

    if not raw:
        return jsonify({"error": "PDF is empty"}), 400

    if not raw.startswith(b"%PDF-"):
        return jsonify({"error": "Invalid PDF file"}), 400

    try:
        result = rag_svc.ingest_pdf(
            data=raw,
            name=name,
            uploaded_by=g.user_id,
        )

        return jsonify({
            "success": True,
            "message": "Medical reference PDF ingested successfully",
            **result,
        }), 201

    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    except Exception as e:
        current_app.logger.exception("Medical PDF ingestion failed")
        return jsonify({
            "error": f"Document ingestion failed ({type(e).__name__})"
        }), 500