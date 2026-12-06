"""
Auth.

Two modes:

  DEMO MODE (default when Supabase is not configured)
      Every request is treated as a local demo user. This exists so the app
      runs on your laptop with `npm run dev` and zero setup. A banner in the UI
      makes it obvious, and /api/health reports it.

  REAL MODE (Supabase env vars present)
      The React app signs in with Supabase, receives a JWT, and sends it as
      `Authorization: Bearer <token>`. We verify it against the project's public
      JWKS -- not a shared secret, because Supabase is moving to asymmetric keys.

Set DEMO_MODE=0 to force real auth even if nothing is configured.
"""
from __future__ import annotations

import os
from functools import wraps

from flask import g, jsonify, request

_jwks = None
_demo = True


def init_app(app) -> None:
    global _jwks, _demo
    url = os.environ.get("SUPABASE_URL")
    force = os.environ.get("DEMO_MODE")

    if force == "0":
        _demo = False
    else:
        _demo = not bool(url and os.environ.get("SUPABASE_ANON_KEY"))

    if not _demo:
        if not url:
            app.logger.error("DEMO_MODE=0 but SUPABASE_URL is missing; auth will reject everything")
            return
        import jwt
        try:
            _jwks = jwt.PyJWKClient(f"{url.rstrip('/')}/auth/v1/.well-known/jwks.json")
        except Exception as e:  # noqa: BLE001
            app.logger.error("could not build JWKS client: %s", e)
    else:
        app.logger.warning("running in DEMO MODE: all requests are treated as one local user")


def is_demo() -> bool:
    return _demo


def decode_token(token: str) -> dict:
    import jwt
    if _jwks is None:
        raise RuntimeError("auth is not configured")
    key = _jwks.get_signing_key_from_jwt(token).key
    return jwt.decode(token, key, algorithms=["ES256", "RS256"],
                      audience="authenticated", options={"verify_exp": True})


DEMO_CLAIMS = {"sub": "demo-user", "app_metadata": {"role": "admin"}}


def _claims() -> dict | None:
    if _demo:
        return DEMO_CLAIMS
    hdr = request.headers.get("Authorization", "")
    if not hdr.startswith("Bearer "):
        return None
    try:
        return decode_token(hdr[7:])
    except Exception:  # noqa: BLE001
        return None


def require_user(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        claims = _claims()
        if not claims:
            return jsonify({"error": "unauthorized"}), 401
        g.user_id = claims.get("sub", "unknown")
        # role comes from app_metadata because users cannot edit it.
        g.role = (claims.get("app_metadata") or {}).get("role", "patient")
        return fn(*a, **kw)
    return wrapper


def require_admin(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        claims = _claims()
        if not claims:
            return jsonify({"error": "unauthorized"}), 401
        role = (claims.get("app_metadata") or {}).get("role", "patient")
        if role != "admin":
            return jsonify({"error": "forbidden"}), 403
        g.user_id = claims.get("sub", "unknown")
        g.role = role
        return fn(*a, **kw)
    return wrapper
