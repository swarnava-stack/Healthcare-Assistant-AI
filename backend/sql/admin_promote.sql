-- Promote one account to admin. Run ONCE, in the Supabase SQL editor.
--
-- Why SQL and not app code: the role must go into app_metadata, which the user
-- cannot edit. Supabase does not let you set app_metadata from SQL directly, so
-- we use the admin API path below (run seed_admin.py instead of this file if you
-- prefer). This file documents the intent and provides the check.

-- 1. Verify the trigger exists so profiles auto-create on signup:
create or replace function public.handle_new_user()
returns trigger language plpgsql security definer set search_path = public as $$
begin
  insert into public.profiles (id, full_name)
  values (new.id, coalesce(new.raw_user_meta_data->>'full_name', ''))
  on conflict (id) do nothing;
  return new;
end $$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function public.handle_new_user();

-- 2. Mirror role into profiles for easy joins (the authoritative copy is still
--    app_metadata; this is a convenience copy updated by seed_admin.py).
alter table profiles
  add column if not exists role_synced_at timestamptz;

-- 3. Check who is admin (app_metadata is not shown here; use seed_admin.py)
select id, email, raw_app_meta_data->>'role' as role
from auth.users
order by created_at;
