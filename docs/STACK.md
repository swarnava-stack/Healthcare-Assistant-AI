# Stack — Python + Flask + React, kept small

Your requirement: Python, Flask backend, React frontend, minimum number of
technologies, all free.

## The seven things

| # | What | Why it's here | Free? |
|---|---|---|---|
| 1 | Python 3.11 | runs everything | yes |
| 2 | Flask | your API server | yes |
| 3 | React + Vite | your UI | yes |
| 4 | Supabase | login + database + file storage, one service | yes, free tier |
| 5 | LangChain | Gemini + RAG wiring | yes |
| 6 | Gemini Flash | the chat model | yes, free tier |
| 7 | scikit-learn | the cancer model | yes |

Seven. Compare with the 11-item version: no SQLite, no separate vector
database, no gunicorn-required host, no Docker, no MLflow, no Pinecone.

## What each one is, in one line

- **Flask** — receives requests, checks the login, returns JSON.
- **React** — draws the page, calls Flask, shows results.
- **Supabase** — you sign up on their website; it gives you login, a Postgres
  database, and file storage. You never install Postgres.
- **LangChain** — connects your Python to Gemini, and does the
  "find similar documents" step (RAG).
- **Gemini Flash** — writes the diet/prevention text.
- **scikit-learn** — the model that scores a scan.

## Two installs

```bash
# backend
cd backend && pip install -r requirements.txt

# frontend
cd frontend && npm install
```

## Who talks to whom

```
React (browser)
   │  login              → Supabase Auth     (returns a JWT)
   │  API calls + JWT    → Flask
   │                        ├→ Supabase DB / Storage   (JWT verified first)
   │                        ├→ scikit-learn model      (local file)
   │                        └→ LangChain → Gemini      (server key)
   └─ never talks to Gemini or the database directly
```

That last line is the security story: only Flask holds the secret keys.

## Where LangChain actually appears

One file: `backend/app/services/chat.py`. Three pieces:

| Piece | Purpose |
|---|---|
| `ChatGoogleGenerativeAI` | send the question to Gemini |
| `SupabaseVectorStore` | search guideline text stored in Supabase |
| message history | keep the last 6 turns |

Because LangChain can use Supabase's own `pgvector` table, **you don't add a
second database for RAG.** That's what keeps the stack at seven.

## Confidence: three separate systems, don't mix them up

| Where | How confidence is computed | Trustworthy? |
|---|---|---|
| Scan | trust model from `src/trust.py` + conformal threshold | yes, measured on a test set |
| Chat | retrieval + rule heuristic in `chat.py` | weak, and labelled as such |
| Gemini's own opinion | not used | no — LLMs are overconfident |

Never ask Gemini "how confident are you" and display the answer. It is not a
probability.

## Things deliberately not included

| Not included | Because |
|---|---|
| SQLite | conflicts with Supabase user IDs |
| Pinecone / Turbopuffer | pgvector is already inside Supabase |
| React Router / Redux | two panels, one page |
| Docker | a venv works for a demo |
| Celery / Redis | no background jobs at this size |
| Staging output | labels are binary; can't be learned |
| Torch in the server | optional; see below |

## About torch

`src/features.py` uses torch to turn a scan into a vector. Torch is ~500MB.

Two options:

**Option A — install it (best quality).** Add the two torch lines in
`backend/requirements.txt`, then call the same functions in `/api/scan`.

**Option B — keep it out (fastest demo).** Run `src/features.py` on your
machine, and have the scan endpoint accept a precomputed `features` field.
The endpoint already supports this and returns a clear "not scored" message
when features are missing.

Either way, say which you did in your report.

## Order to build

1. `python -m tests.smoke` in `backend/` — proves routing, triage, honesty.
2. Supabase project → run `sql/schema.sql`.
3. `.env` filled → `python run.py` → `/api/health` shows what loaded.
4. `npm run dev` → sign up → upload page and chat page appear.
5. Train the model with `src/` → point `MODEL_PATH` at it.
6. Seed admin → visit admin route as a patient first, confirm 403.
