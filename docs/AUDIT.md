# Project Audit

Inspected: all 40 source files in the workspace. Findings below are from reading
the actual code, not from filenames.

## Headline finding

**The project title is not yet supported by the code.** There is no RAG index and
no hallucination detection. The name is aspirational.

Specifically:
- `backend/chat.py` does not exist. The real file is `backend/app/services/chat.py`.
- `_retrieve()` in that file queries a pgvector table that **nothing ever writes to**.
  The `documents` table is empty, so retrieval returns `[]` on every call and the
  answer is never grounded. RAG is plumbed but not functional.
- There is **no** grounding/verification layer. The only output checking is a regex
  that strips drug names. That is a safety filter, not hallucination detection.
- The image model is **not a CNN**. It is a logistic regression over 32×32 greyscale
  pixels (`backend/image_features.py` + `src/make_demo_model.py`). No PyTorch, no
  Grad-CAM, no three-class output.

## 1. Fully implemented and working

| Area | Evidence |
|---|---|
| Flask app factory, CORS, error handlers | `backend/app/__init__.py` |
| Module split (auth / db / routes / services) | 6 files, no monolith |
| Supabase JWT verification via JWKS (ES256/RS256) | `auth.py` |
| Role from `app_metadata`, not `user_metadata` | `auth.py` — correct and important |
| Local demo mode when Supabase absent | `auth.py`, `/api/health` reports it honestly |
| Triage rules run **before** the LLM | `services/triage.py` + `triage_rules.yaml` |
| Upload validation (extension, size, empty, corrupt) | `routes.py` — all return 4xx |
| Abstain-or-report contract for scans | `services/model.py` |
| Out-of-distribution abstention | `model.py` — unfamiliar images get no score |
| RLS on profiles / scans / chats / documents | `sql/schema.sql` |
| Offline chat mode with no API key | `chat.py` — labelled, not faked |
| 29 backend checks, no network needed | `backend/tests/smoke.py` |
| One-command launcher | `dev.py` |

These are preserved. No rewrite of auth, triage, upload validation or the
abstain contract.

## 2. Partially implemented

| Area | What exists | What is missing |
|---|---|---|
| RAG | `_retrieve()` + `documents` table + `match_documents()` | ingestion, chunking, embeddings, document metadata, page refs |
| Chat | Gemini call, JSON schema, drug lint, disclaimer | source citations, grounding status, chat persistence |
| Scans | upload → predict → optional DB insert | history endpoint, scan detail, reports table, Grad-CAM path |
| Datasets | manifest / split / label tooling | three-class support; IQ-OTH label-typo handling was broken (fixed) |
| Frontend | upload panel, chat panel, banners | dashboard, history, source citations, verification badges |

## 3. Missing entirely

- Document ingestion pipeline (PDF → text → chunks → embeddings → pgvector)
- Grounding verification (claim-level support checking)
- `predictions`, `reports`, `scan_images`, `document_chunks`, `chat_history` tables
- Grad-CAM generation and storage
- PyTorch CNN (three-class), training loop, checkpointing
- Evaluation: confusion matrix, per-class P/R/F1, training plots
- Scan history / report viewing endpoints and UI
- Admin document upload

## 4. Incorrect or inefficient

| Issue | Why it matters |
|---|---|
| Binary labels only | Spec requires Normal / Benign / Malignant |
| `label_from_path` matched `benign` only | IQ-OTH mirror spells it **Bengin**; benign scans were labelled malignant via the parent folder name. **Fixed** |
| `documents` table has no `document_id` / page metadata | citations cannot point at a source |
| Model loaded lazily with a `_tried` flag | fine, but no reload path after retraining |
| `chats` table stores no message text | cannot show history, by design, but the spec wants history |
| No request-body size guard on chat | 4000-char check exists; prompt assembly is bounded. OK |

## 5. Security review

Good:
- Service-role key is server-only; `frontend/.env.example` documents that it must never appear there.
- `.env` is gitignored; `.env.example` files contain no real values.
- RLS enabled on every table that holds user data.
- Backend re-checks ownership via `auth.uid() = user_id` policies **and** the `require_user` guard.
- Upload extension allowlist, 25 MB cap, empty-file rejection.

Gaps to close:
- No API rate limiting. A student prototype can live without it, but a single
  script could burn the Gemini free tier.
- `reports` and `predictions` will need RLS policies that join through `scans`
  (a user must not read another user's report by guessing an ID).
- No `SECURITY DEFINER` review needed; the profile trigger is the only one.

## 6. Database design problems

- `scans` mixes upload state, prediction output and a `decision` enum in one row.
  Splitting `predictions` out lets you keep a model's output history when you
  retrain.
- No `scan_images` table, so multi-file scans (a CT series) cannot be represented.
- No `document_chunks.document_id`, so citations cannot resolve to a document.
- `chat_history` absent, so the UI cannot show past conversations.

Design decision: **extend, do not replace.** `schema_v2.sql` uses
`create table if not exists` and `alter table ... add column if not exists`, so it
is safe to run on an existing database without destroying data. The existing
`documents` table shape is preserved because LangChain's `SupabaseVectorStore`
depends on it (`content`, `metadata`, `embedding` + `match_documents`).

## 7. AI/ML limitations (must be stated in the report)

1. **IQ-OTH/NCCD has no patient identifiers.** 1190 slices from 110 patients, but
   the archive does not say which slice belongs to which patient. Patient-level
   splitting is therefore **impossible** for this dataset. Any split is slice-level,
   and slices from one patient can appear in both train and test. This inflates
   accuracy. It cannot be fixed by code.
2. The archive contains **two** copies of some images (the 1190-file and the
   2073-file variants circulating on Kaggle). Do not merge them; that is
   duplication, not extra data.
3. `valid(1).zip` is a **chest X-ray** set, not CT. Mixing it with IQ-OTH would
   train on two different modalities with incompatible appearance. Separate.
4. Dataset is small (110 patients). Per-class metrics will have wide confidence
   intervals. Report them.
5. Grad-CAM shows where the network looked. It is not evidence of cancer.

## 8. Frontend/backend integration problems

- Frontend had no error surface for a failed `/api/health` (added).
- No `Authorization` header when auth is disabled — correct, but must never be
  enabled in production without Supabase configured (`DEMO_MODE=0` enforces it).
- No display of retrieved sources, so the "RAG" claim was invisible to a user.

## 9. Prioritised improvement plan

| # | Change | Why first |
|---|---|---|
| 1 | Grounding verifier (`services/grounding.py`) | The project's name depends on it |
| 2 | Document ingestion (`services/rag.py`, `/api/documents`) | Makes RAG real |
| 3 | Schema v2 migration | Needed by 1, 2, 6 |
| 4 | Three-class manifest support | Spec requirement |
| 5 | PyTorch CNN + Grad-CAM | Spec requirement (unverifiable here) |
| 6 | History / reports endpoints + UI | Makes it demonstrable |
| 7 | Docs, migrations, .env.example | Handover |

## 10. What could not be tested in this environment

| Item | Reason |
|---|---|
| PyTorch training and inference | CPU wheel install failed in the sandbox; no GPU |
| Grad-CAM rendering | depends on torch |
| Live Supabase queries | no credentials |
| Live Gemini calls | no API key |
| PDF ingestion against real PDFs | no PDFs supplied |

Written and code-reviewed, but marked unverified: `ml/train.py`,
`backend/app/services/cnn.py`, `backend/app/services/gradcam.py`, ingestion with
`pypdf`, and every Supabase write path.
