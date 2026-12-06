-- Run this in Supabase SQL editor, once.
-- Assumes you enabled Auth already (it exists by default).

create extension if not exists vector;

-- one row per user, 1:1 with auth.users
create table if not exists profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text,
  role text not null default 'patient' check (role in ('patient','admin')),
  consent_version text,
  created_at timestamptz not null default now()
);

-- scans. no stage column: we have no stage labels, so we do not store a guess.
create table if not exists scans (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references profiles(id) on delete cascade,
  storage_path text,
  status text not null default 'queued',
  probability numeric,
  confidence_score numeric,
  decision text check (decision in ('report','abstain')),
  model_version text,
  created_at timestamptz not null default now()
);

-- chat transcripts. keep separately so admin can aggregate without reading text.
create table if not exists chats (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references profiles(id) on delete cascade,
  created_at timestamptz not null default now(),
  triage_level text,
  abstained boolean default false
);

-- guideline chunks for RAG (LangChain SupabaseVectorStore expects this shape)
create table if not exists documents (
  id bigserial primary key,
  content text,
  metadata jsonb,
  embedding vector(768)          -- gemini embedding-001 dimension
);

create or replace function match_documents(
  query_embedding vector(768),
  match_count int default 4,
  filter jsonb default '{}'
) returns table (id bigint, content text, metadata jsonb, similarity float)
language plpgsql as $$
begin
  return query
  select d.id, d.content, d.metadata,
         1 - (d.embedding <=> query_embedding) as similarity
  from documents d
  where d.metadata @> filter
  order by d.embedding <=> query_embedding
  limit match_count;
end $$;

-- ---------- Row Level Security ----------
alter table profiles  enable row level security;
alter table scans     enable row level security;
alter table chats     enable row level security;
alter table documents enable row level security;

-- a user sees only their own profile
drop policy if exists "own profile" on profiles;
create policy "own profile" on profiles
  for select using (auth.uid() = id);

-- a user sees only their own scans
drop policy if exists "own scans" on scans;
create policy "own scans" on scans
  for select using (auth.uid() = user_id);
drop policy if exists "own scans insert" on scans;
create policy "own scans insert" on scans
  for insert with check (auth.uid() = user_id);

-- a user sees only their own chats
drop policy if exists "own chats" on chats;
create policy "own chats" on chats
  for select using (auth.uid() = user_id);

-- guidelines are readable by any logged-in user
drop policy if exists "docs readable" on documents;
create policy "docs readable" on documents
  for select using (auth.role() = 'authenticated');
