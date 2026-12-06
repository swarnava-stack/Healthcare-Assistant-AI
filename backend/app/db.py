
"""
Supabase access, entirely optional.

Two clients:
  anon()     -- public key, respects Row Level Security
  service()  -- secret key, bypasses RLS. Server only.
"""
from __future__ import annotations

import os

_anon = None
_service = None


def init_app(app) -> None:
    global _anon, _service

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_ANON_KEY")
    svc = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")

    if not url or not key:
        app.logger.warning(
            "Supabase not configured: scans and chats will not be saved"
        )
        return

    from supabase import create_client

    try:
        _anon = create_client(url, key)

        if svc:
            _service = create_client(url, svc)

        app.logger.info("Supabase client initialized successfully")

    except Exception as e:
        _anon = None
        _service = None
        app.logger.error("Supabase client failed: %s", e)


def configured() -> bool:
    return _anon is not None


def service():
    if _service is None:
        raise RuntimeError("service role key not configured")
    return _service


def anon():
    if _anon is None:
        raise RuntimeError("Supabase not configured")
    return _anon


def status() -> dict:
    return {
        "supabase": configured(),
        "service_role": _service is not None
    }
