-- Seq-Sight schema (variant B: IMDB sentiment).
-- Apply in the Supabase SQL editor, or: psql "$DATABASE_URL" -f db/migrations/001_init.sql
-- Idempotent: safe to run more than once.

create extension if not exists pgcrypto;

-- Supabase already has the `anon` role; plain Postgres (local dev, CI) does not.
do $$ begin
    if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if;
end $$;

-- 1. Training corpus -------------------------------------------------------
create table if not exists public.sequences (
    id          bigint generated always as identity primary key,
    review_text text      not null,
    label       smallint  not null check (label in (0, 1)),   -- 0 = negative, 1 = positive
    split       text      not null check (split in ('train', 'val', 'test')),
    source_idx  integer,                                       -- row index in the source file, for reproducibility
    unique (split, source_idx)
);
create index if not exists sequences_split_idx on public.sequences (split);

-- 2. Training runs ----------------------------------------------------------
create table if not exists public.runs (
    id               uuid primary key default gen_random_uuid(),
    model_type       text        not null check (model_type in ('lstm', 'attention')),
    hyperparameters  jsonb       not null,
    headline_metric  text        not null default 'test_accuracy',
    headline_value   double precision not null,
    metrics          jsonb       not null default '{}'::jsonb,  -- accuracy, f1, ece, loss curves, timings
    examples         jsonb       not null default '{}'::jsonb,  -- illustrative inputs + failure gallery
    n_params         integer,
    seed             integer,
    is_serving       boolean     not null default false,
    created_at       timestamptz not null default now()
);
create index if not exists runs_model_type_idx on public.runs (model_type, created_at desc);

-- 3. Served predictions (the audit trail) -----------------------------------
create table if not exists public.predictions (
    id                        bigint generated always as identity primary key,
    input_hash                text        not null,           -- HMAC-SHA256 of normalized text, never the text
    predicted_value_or_label  text        not null,           -- 'positive' | 'negative'
    confidence                double precision not null,      -- P(predicted label)
    attention_vector_json     jsonb,                          -- {"cls": [...], "matrix": [[...]], "tokens": [...]|null}
    served_by_run_id          uuid        not null references public.runs (id),
    n_tokens                  integer     not null,
    uncertain                 boolean     not null default false,
    latency_ms                double precision,
    created_at                timestamptz not null default now()
);
create index if not exists predictions_created_idx on public.predictions (created_at desc);
create index if not exists predictions_run_idx on public.predictions (served_by_run_id);

-- Row-level security ----------------------------------------------------------
-- The FastAPI service connects with the database password (bypasses RLS) and is the only writer.
-- The Streamlit app uses the public anon key and may only READ runs and predictions.
-- The corpus is not exposed to the anon key at all.
alter table public.sequences   enable row level security;
alter table public.runs        enable row level security;
alter table public.predictions enable row level security;

drop policy if exists "anon read runs" on public.runs;
create policy "anon read runs" on public.runs for select to anon using (true);

drop policy if exists "anon read predictions" on public.predictions;
create policy "anon read predictions" on public.predictions for select to anon using (true);

grant usage on schema public to anon;
grant select on public.runs, public.predictions to anon;
revoke all on public.sequences from anon;

-- Comparison view used by the README table (db/comparison.sql) and the Streamlit app.
create or replace view public.latest_runs with (security_invoker = true) as
select distinct on (model_type)
       id, model_type, headline_metric, headline_value,
       (metrics ->> 'test_f1')::double precision       as test_f1,
       (metrics ->> 'test_ece')::double precision      as test_ece,
       (metrics ->> 'train_seconds')::double precision as train_seconds,
       n_params, seed, hyperparameters, created_at
from public.runs
order by model_type, is_serving desc, created_at desc;

grant select on public.latest_runs to anon;
