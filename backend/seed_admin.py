"""
Seed one admin account. Run this from your machine, once:

    cd backend
    python seed_admin.py you@example.com

Requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env.

The role is written to app_metadata, NOT user_metadata. user_metadata is
editable by the signed-in user, so putting a role there would let any patient
promote themselves to admin.
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python seed_admin.py <email>")
        return 2
    email = sys.argv[1].strip().lower()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        print("[fatal] SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in .env")
        return 1

    from supabase import create_client
    sb = create_client(url, key)

    found = None
    page = 1
    while found is None and page <= 20:
        users = sb.auth.admin.list_users(page=page, per_page=200)
        if not users:
            break
        for u in users:
            if (u.email or "").lower() == email:
                found = u
                break
        page += 1

    if found is None:
        print(f"[fatal] no account for {email}. Sign up in the app first, then re-run.")
        return 1

    sb.auth.admin.update_user_by_id(found.id, {"app_metadata": {"role": "admin"}})
    sb.table("profiles").upsert({"id": found.id, "role": "admin"}).execute()

    print(f"[ok] {email} is now admin (id {found.id})")
    print("     Sign out and back in so the JWT picks up the new app_metadata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
