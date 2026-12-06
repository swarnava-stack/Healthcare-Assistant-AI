"""
Backend smoke test. No network, no Supabase, no Gemini key needed.

    cd backend && python -m tests.smoke

Checks the things that actually matter:
  * health reports demo mode honestly
  * a real image upload returns a decision
  * abstain never includes a percentage
  * breathlessness trips the rules instead of reaching the LLM
  * a patient cannot read the admin route; an admin can
  * bad input is rejected with 4xx, not a 500
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)
os.environ.setdefault("FLASK_SECRET_KEY", "test")

from app import auth, create_app  # noqa: E402


def make_png(w=200, h=200, bright_blob=True) -> bytes:
    import numpy as np
    from PIL import Image

    img = np.full((h, w), 40, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    body = ((xx - w / 2) / (w * 0.4)) ** 2 + ((yy - h / 2) / (h * 0.46)) ** 2 <= 1
    img[body] = 130
    for cx in (w * 0.35, w * 0.65):
        lung = ((xx - cx) / (w * 0.15)) ** 2 + ((yy - h * 0.48) / (h * 0.26)) ** 2 <= 1
        img[lung] = 55
    if bright_blob:
        blob = ((xx - w * 0.6) ** 2 + (yy - h * 0.5) ** 2) <= 10 ** 2
        img[blob] = 110
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    app = create_app(serve_frontend=False)
    fails: list[str] = []

    def check(name: str, cond: bool, extra: str = "") -> None:
        print(("PASS  " if cond else "FAIL  ") + name + (f"   [{extra}]" if extra and not cond else ""))
        if not cond:
            fails.append(name)

    client = app.test_client()

    # --- health ---
    r = client.get("/api/health")
    h = r.get_json()
    check("health returns 200", r.status_code == 200, str(r.status_code))
    check("health reports demo_mode", h.get("demo_mode") is True, json.dumps(h)[:200])
    check("health reports model status", isinstance(h.get("model", {}).get("model_loaded"), bool))

    # --- auth in demo mode ---
    r = client.get("/api/me")
    check("demo mode allows /api/me", r.status_code == 200, str(r.status_code))
    check("demo user is admin", (r.get_json() or {}).get("role") == "admin")

    # --- scan upload ---
    r = client.post("/api/scan",
                    data={"file": (io.BytesIO(make_png()), "scan.png")},
                    content_type="multipart/form-data")
    body = r.get_json() or {}
    check("scan upload returns 200", r.status_code == 200, json.dumps(body)[:250])
    check("scan has a decision", body.get("decision") in {"report", "abstain"},
          str(body.get("decision")))
    check("scan detects modality", body.get("modality_detected") in {"ct", "cxr"},
          str(body.get("modality_detected")))

    if body.get("decision") == "abstain":
        check("abstain has no risk_percent", body.get("risk_percent") is None,
              json.dumps(body)[:200])
        check("abstain has a message", bool(body.get("message")))
    else:
        check("report has a numeric risk_percent",
              isinstance(body.get("risk_percent"), (int, float)))
        check("risk_percent within 0-100",
              0 <= body["risk_percent"] <= 100, str(body.get("risk_percent")))

    # --- bad uploads ---
    r = client.post("/api/scan", data={"file": (io.BytesIO(b"x"), "notes.txt")},
                    content_type="multipart/form-data")
    check("bad extension rejected (400)", r.status_code == 400, str(r.status_code))
    r = client.post("/api/scan", data={"file": (io.BytesIO(b""), "empty.png")},
                    content_type="multipart/form-data")
    check("empty file rejected (400)", r.status_code == 400, str(r.status_code))
    r = client.post("/api/scan", data={}, content_type="multipart/form-data")
    check("missing file rejected (400)", r.status_code == 400, str(r.status_code))
    r = client.post("/api/scan",
                    data={"file": (io.BytesIO(b"not an image"), "fake.png")},
                    content_type="multipart/form-data")
    check("corrupt image rejected (400)", r.status_code == 400, str(r.status_code))

    # --- chat: red flag must be caught by rules ---
    r = client.post("/api/chat",
                    json={"message": "I have breathlessness and chest pain",
                          "age": 21, "symptoms": ["breathlessness", "chest pain"]})
    body = r.get_json() or {}
    check("chat returns 200", r.status_code == 200, str(r.status_code))
    check("breathlessness is urgent", (body.get("triage") or {}).get("urgent") is True,
          json.dumps(body)[:250])
    check("urgent response abstains", body.get("abstained") is True)
    check("urgent response mode is triage", body.get("mode") == "triage")
    check("urgent response gives no diet plan",
          "diet" not in (body.get("structured") or {}))

    # --- chat: ordinary symptoms ---
    r = client.post("/api/chat",
                    json={"message": "mild cough for two days", "age": 30,
                          "symptoms": ["cough"], "duration_days": 2})
    body = r.get_json() or {}
    check("ordinary chat returns 200", r.status_code == 200, str(r.status_code))
    check("ordinary chat gives a reply", bool(body.get("reply")))
    check("confidence is a number", isinstance(body.get("confidence"), (int, float)))
    check("confidence is not overclaimed", (body.get("confidence") or 0) <= 0.9,
          str(body.get("confidence")))
    check("chat always carries a disclaimer", bool(body.get("disclaimer")))

    # --- chat input validation ---
    r = client.post("/api/chat", json={})
    check("empty message rejected (400)", r.status_code == 400, str(r.status_code))
    r = client.post("/api/chat", data="not json", content_type="application/json")
    check("invalid json rejected (400)", r.status_code == 400, str(r.status_code))

    # --- admin ---
    r = client.get("/api/admin/scans")
    check("admin route works in demo mode", r.status_code == 200, str(r.status_code))

    # --- admin blocked for a patient ---
    orig = auth.DEMO_CLAIMS
    auth.DEMO_CLAIMS = {"sub": "p1", "app_metadata": {"role": "patient"}}
    r = client.get("/api/admin/scans")
    check("patient blocked from admin (403)", r.status_code == 403, str(r.status_code))
    auth.DEMO_CLAIMS = orig

    # --- real auth mode must reject a missing token ---
    auth._demo = False
    r = client.get("/api/me")
    check("real mode rejects no token (401)", r.status_code == 401, str(r.status_code))
    auth._demo = True

    print()
    if fails:
        print(f"[FAIL] {len(fails)} check(s) failed: {fails}")
        return 1
    print("[PASS] backend smoke test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
