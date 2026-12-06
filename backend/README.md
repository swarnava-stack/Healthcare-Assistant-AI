# Backend — Flask API

Four modules, three endpoints. That's the whole server.

```
app/
  __init__.py        create_app, CORS, health check
  auth.py            Supabase JWT verification, require_user / require_admin
  db.py              anon + service clients (service = server only)
  routes.py          /api/me, /api/scan, /api/chat, /api/admin/scans
  services/
    model.py         loads joblib artefacts, abstain-or-report decision
    triage.py        plain-Python red flag rules (runs before Gemini)
    triage_rules.yaml
    chat.py          LangChain + Gemini, JSON output, no-drugs lint
sql/
  schema.sql         tables, pgvector, RLS policies
  admin_promote.sql  profile trigger + admin check
tests/
  smoke.py           18 checks, no network needed
```

## Run it

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then fill in the keys
python -m tests.smoke              # 18 checks, no internet required
python run.py                      # http://localhost:5000
```

`GET /api/health` tells you what loaded.

## Supabase setup, in order

1. Create a project at supabase.com (free tier is fine).
2. SQL Editor → paste `sql/schema.sql` → Run.
3. Storage → New bucket → **`scans`** → keep it **Private**.
4. Project Settings → API → copy the URL, anon key, service role key into `.env`.
5. Run the app, sign up once through React.
6. `python seed_admin.py you@example.com` → then sign out and back in.

Step 6 matters: the admin role lives in `app_metadata`, and the JWT only picks
it up on a fresh login.

## The two rules that keep this safe

**Rule 1 — the service role key never leaves the server.**
It bypasses every RLS policy. If it reaches the browser, anyone can read every
patient record.

**Rule 2 — the role check reads `app_metadata`, never `user_metadata`.**
Users can edit `user_metadata` themselves, so a role stored there can be
self-granted. `app_metadata` is server-only.

## Endpoints

| Method | Path | Auth | Returns |
|---|---|---|---|
| GET | `/api/health` | none | which services loaded |
| GET | `/api/me` | user | user id, role |
| POST | `/api/scan` | user | risk % + decision, or abstain |
| POST | `/api/chat` | user | reply, triage, confidence |
| GET | `/api/admin/scans` | admin | aggregate rows only |

`/api/scan` currently expects the feature vector posted as a `features`
form field, produced by `src/features.py`. Wiring torch into the server is
optional; see `docs/STACK.md`.

## Honesty contract

`services/model.py` has one branch that defines the project:

```python
if trust < TRUST_Q:
    return {"decision": "abstain", "risk_percent": None, ...}
```

When confidence is low, **no percentage is returned at all** — not zero, not
greyed out. The React card renders `— no score —`. Change this only if you are
prepared to defend showing a number the model cannot support.
