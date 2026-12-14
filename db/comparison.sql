-- Generates the README "Baseline vs. Attention" table straight from the runs table.
-- Run with: python db/make_readme_table.py   (or paste into the Supabase SQL editor)
select model_type                                   as model,
       round((headline_value * 100)::numeric, 2)     as test_accuracy_pct,
       round(test_f1::numeric, 4)                    as test_f1,
       round(test_ece::numeric, 4)                   as test_ece,
       n_params,
       round(train_seconds::numeric, 0)              as train_seconds,
       hyperparameters ->> 'epochs'                  as epochs,
       seed,
       left(id::text, 8)                             as run_id
from public.latest_runs
order by model_type desc;
