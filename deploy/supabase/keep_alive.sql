-- Keep-alive for the free Supabase project (see .github/workflows/keep-alive.yml).
-- Free projects pause after 7 days without database activity, and a request the
-- database refuses (401 "permission denied") does not count. This function gives
-- the public key one harmless call that succeeds: it only returns the time and
-- reads no tables.
create or replace function public.keep_alive()
returns timestamptz
language sql
stable
set search_path = ''
as $$ select now() $$;

revoke all on function public.keep_alive() from public;
grant execute on function public.keep_alive() to anon, authenticated;

-- Let the REST API see the new function straight away.
notify pgrst, 'reload schema';
