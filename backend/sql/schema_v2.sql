-- ============================================================
-- schema_v2.sql  —  additive migration for an EXISTING database
-- ============================================================
-- Safe to run on top of schema.sql. Uses IF NOT EXISTS everywhere and never
-- drops a table or column, so existing rows survive.
--
-- Run order:  schema.sql -> schema_v2.sql
-- ============================================================

create extension if not exists vector;

-- ------------------------------------------------------------
-- 1. profiles: keep as-is, add the display fields the UI needs
-- ------------------------------------------------------------
alter table profiles add column if not exists email text;
alter table profiles add column if not exists updated_at timestamptz default now();

-- ------------------------------------------------------------
-- 2. scans: upload lifecycle only. Predictions move to their own table so a
--    retrained model does not overwrite history.
-- ------------------------------------------------------------
alter table scans add column if not exists original_filename text;
alter table scans add column if not exists file_size_bytes bigint;
alter table scans add column if not exists modality text default 'ct';
alter table scans add column if not exists error_message text;

-- ------------------------------------------------------------
-- 3. scan_images: one row per uploaded file (a CT series is many files)
-- ------------------------------------------------------------
create table if not exists scan_images (
  id uuid primary key default gen_random_uuid(),
  scan_id uuid not null references scans(id) on delete cascade,
  storage_path text not null,
  filename text not null,
  image_type text default 'ct',
  width int,
  height int,
  created_at timestamptz not null default now()
);
create index if not exists scan_images_scan_id_idx on scan_images(scan_id);

-- ------------------------------------------------------------
-- 4. predictions: one row per inference run. Three-class.
-- ------------------------------------------------------------
create table if not exists predictions (
  id uuid primary key default gen_random_uuid(),
  scan_id uuid not null references scans(id) on delete cascade,
  predicted_class text not null
    check (predicted_class in ('normal','benign','malignant')),
  -- full probability distribution, so nothing is lost
  probs jsonb not null default '{}'::jsonb,
  confidence numeric,
  decision text not null default 'report'
    check (decision in ('report','abstain')),
  model_version text,
  created_at timestamptz not null default now()
);
create index if not exists predictions_scan_id_idx on predictions(scan_id);

-- ------------------------------------------------------------
-- 5. reports: generated explanation + Grad-CAM artefact
-- ------------------------------------------------------------
create table if not exists reports (
  id uuid primary key default gen_random_uuid(),
  scan_id uuid not null references scans(id) on delete cascade,
  prediction_id uuid references predictions(id) on delete set null,
  explanation text,
  gradcam_path text,
  created_at timestamptz not null default now()
);
create index if not exists reports_scan_id_idx on reports(scan_id);

-- ------------------------------------------------------------
-- 6. documents: schema.sql already created this for LangChain's
--    SupabaseVectorStore (content / metadata / embedding / match_documents).
--    We add the relational columns and keep the vector table working.
-- ------------------------------------------------------------
create table if not exists document_registry (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  storage_path text,
  document_type text default 'pdf',
  page_count int,
  chunk_count int default 0,
  uploaded_by uuid references profiles(id) on delete set null,
  status text default 'pending'
    check (status in ('pending','processing','ready','failed')),
  error_message text,
  created_at timestamptz not null default now()
);

-- Which embedding model produced this document's vectors. Two documents embedded
-- with different models live in different vector spaces and must never be
-- compared. Recording it makes that visible instead of silently wrong.
alter table document_registry
  add column if not exists embedding_model text;

-- ------------------------------------------------------------
-- 7. document_chunks: the retrievable units.
--    document_id lives in metadata for LangChain compatibility, and in its own
--    column here so SQL joins do not have to parse JSON.
-- ------------------------------------------------------------
create table if not exists document_chunks (
  id bigserial primary key,
  document_id uuid not null references document_registry(id) on delete cascade,
  chunk_index int not null,
  content text not null,
  page_number int,
  token_estimate int,
  embedding vector(768),
  created_at timestamptz not null default now()
);
create index if not exists document_chunks_document_id_idx
  on document_chunks(document_id);

-- Approximate nearest neighbour index. Lists=100 is sensible for a few
-- thousand chunks; raise it if the corpus grows.
create index if not exists document_chunks_embedding_idx
  on document_chunks using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

-- ------------------------------------------------------------
-- 8. chat_history: full transcript, per user and per conversation
-- ------------------------------------------------------------
create table if not exists chat_history (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references profiles(id) on delete cascade,
  conversation_id uuid not null,
  user_message text not null,
  assistant_response text,
  sources jsonb default '[]'::jsonb,
  grounding jsonb default '{}'::jsonb,
  triage_level text,
  abstained boolean default false,
  created_at timestamptz not null default now()
);
create index if not exists chat_history_user_idx
  on chat_history(user_id, created_at desc);

-- ------------------------------------------------------------
-- 9. Citations helper: a view so the API can list sources for a chat message
--    without exposing the embedding column.
-- ------------------------------------------------------------
create or replace view chunk_citations as
select
  dc.id            as chunk_id,
  dc.document_id,
  d.name           as document_name,
  dc.chunk_index,
  dc.page_number,
  left(dc.content, 400) as preview
from document_chunks dc
join document_registry d on d.id = dc.document_id;

-- ============================================================
-- ROW LEVEL SECURITY
-- ============================================================
alter table scan_images      enable row level security;
alter table predictions      enable row level security;
alter table reports          enable row level security;
alter table document_registry enable row level security;
alter table document_chunks  enable row level security;
alter table chat_history     enable row level security;

-- scans: owner only
drop policy if exists "own scans" on scans;
create policy "own scans" on scans
  for select using (auth.uid() = user_id);
drop policy if exists "own scans insert" on scans;
create policy "own scans insert" on scans
  for insert with check (auth.uid() = user_id);
drop policy if exists "own scans update" on scans;
create policy "own scans update" on scans
  for update using (auth.uid() = user_id);

-- child tables: reachable only through a scan the caller owns.
-- This is the important part: without it, anyone could read a prediction by
-- guessing its UUID.
drop policy if exists "own scan images" on scan_images;
create policy "own scan images" on scan_images
  for select using (
    exists (select 1 from scans s
            where s.id = scan_images.scan_id and s.user_id = auth.uid())
  );

drop policy if exists "own predictions" on predictions;
create policy "own predictions" on predictions
  for select using (
    exists (select 1 from scans s
            where s.id = predictions.scan_id and s.user_id = auth.uid())
  );

drop policy if exists "own reports" on reports;
create policy "own reports" on reports
  for select using (
    exists (select 1 from scans s
            where s.id = reports.scan_id and s.user_id = auth.uid())
  );

-- chat history: owner only
drop policy if exists "own chat history" on chat_history;
create policy "own chat history" on chat_history
  for select using (auth.uid() = user_id);
drop policy if exists "insert own chat history" on chat_history;
create policy "insert own chat history" on chat_history
  for insert with check (auth.uid() = user_id);

-- documents: readable by any signed-in user, writable only by an admin.
-- app_metadata is server-controlled, so this cannot be self-granted.
create or replace function public.is_admin() returns boolean
language sql stable security definer set search_path = public as $$
  select coalesce(
    (select (raw_app_meta_data->>'role') = 'admin'
       from auth.users where id = auth.uid()),
    false);
$$;

drop policy if exists "docs readable" on documents;
create policy "docs readable" on documents
  for select using (auth.role() = 'authenticated');

drop policy if exists "registry readable" on document_registry;
create policy "registry readable" on document_registry
  for select using (auth.role() = 'authenticated');

drop policy if exists "registry admin write" on document_registry;
create policy "registry admin write" on document_registry
  for insert with check (public.is_admin());

drop policy if exists "chunks readable" on document_chunks;
create policy "chunks readable" on document_chunks
  for select using (auth.role() = 'authenticated');

-- ============================================================
-- STORAGE BUCKETS (private)
-- ============================================================
-- Run these once. `create bucket` and `create policy` on storage.objects are
-- separate because storage is its own schema.
insert into storage.buckets (id, name, public)
values
  ('scans',            'scans',            false),
  ('medical-documents','medical-documents',false),
  ('reports',          'reports',          false)
on conflict (id) do nothing;

-- A user may read/write only their own folder: <user_id>/...
drop policy if exists "own scan files" on storage.objects;
create policy "own scan files" on storage.objects
  for all
  using (
    bucket_id = 'scans'
    and (storage.foldername(name))[1] = auth.uid()::text
  )
  with check (
    bucket_id = 'scans'
    and (storage.foldername(name))[1] = auth.uid()::text
  );

drop policy if exists "own report files" on storage.objects;
create policy "own report files" on storage.objects
  for all
  using (
    bucket_id = 'reports'
    and (storage.foldername(name))[1] = auth.uid()::text
  )
  with check (
    bucket_id = 'reports'
    and (storage.foldername(name))[1] = auth.uid()::text
  );

-- Documents are uploaded by admins and read by signed-in users.
drop policy if exists "docs read" on storage.objects;
create policy "docs read" on storage.objects
  for select using (bucket_id = 'medical-documents' and auth.role() = 'authenticated');

drop policy if exists "docs write admin" on storage.objects;
create policy "docs write admin" on storage.objects
  for insert with check (bucket_id = 'medical-documents' and public.is_admin());

-- ============================================================
-- match_documents: keep the existing signature working, but join through
-- document_chunks so citations resolve to a document name.
-- ============================================================
create or replace function match_documents_v2(
  query_embedding vector(768),
  match_count int default 4,
  min_similarity float default 0.0
)
returns table (
  chunk_id bigint,
  document_id uuid,
  document_name text,
  page_number int,
  content text,
  similarity float
)
language sql stable as $$
  select
    dc.id,
    dc.document_id,
    d.name,
    dc.page_number,
    dc.content,
    1 - (dc.embedding <=> query_embedding) as similarity
  from document_chunks dc
  join document_registry d on d.id = dc.document_id
  where dc.embedding is not null
    and 1 - (dc.embedding <=> query_embedding) >= min_similarity
  order by dc.embedding <=> query_embedding
  limit match_count;
$$;
