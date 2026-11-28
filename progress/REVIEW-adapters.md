status: partial
task: REVIEW-adapters
agent: review session   branch: review/adapters   commit: ee79cdf, 56864c9, 2dea850 (+ this file)
tests run: `python -m pytest tests/unit -q` (4775 passed); `python -m ruff check .` clean;
  `python -m mypy` clean (169 files); `python -m pyright` 0 errors/0 warnings/0 informations;
  `python scripts/check_sql_sinks.py src/mdqm` exit 0. Each fix has its failing test written
  first, then the fix, then green.

## Summary
Bug review of `src/mdqm/adapters/` and `src/mdqm/sql/`. Three real bugs found, each proven by a
failing table-driven unit test first, then fixed:

1. **guard.py allowed state-changing SELECTs.** Measured against the installed sqlglot, these parse
   to ordinary read-looking trees and reached a driver as reads: `pg_stat_statements_reset()`
   (destroys the query store this product mines), `pg_replication_origin_*` (replication state that
   survives a rollback), `pg_replication_slot_advance`, `pg_logical_slot_get_changes`
   (consumes the slot: changes read from it are gone for good), `pg_notify` (delivered to other
   sessions at commit), `brin_summarize_*`/`brin_desummarize_*`/`gin_clean_pending_list` (index
   maintenance writes), and `setseed` (session state, the same class as the already-denied
   `set_config`). Fixed in the denylist/prefixes; the peek/status readers of the same families stay
   allowed.
2. **oracle.plan_summary marked a full partition scan as `PROVEN` pruning.** Measured live on the
   compose Oracle 23ai: a filter the optimizer cannot prune on yields `PARTITION RANGE ALL` with
   numeric `PSTART=1` and the `PSTOP` sentinel `1048575` — the old all-numeric check marked that
   `PROVEN`, telling the agent a full scan was proven pruned. Now `options = ALL` ⇒ `UNPROVEN`;
   pruned plans (`ITERATOR` with numeric bounds) stay `PROVEN`, pinned by the existing test.
3. **elastic `_execute_dsl` hid rows lost to Elasticsearch's ~10k result window.** Measured on 8.15:
   with `track_total_hits: true` the response carries only 10 000 hits while `hits.total.value`
   says more matched; the old code reported `dropped_rows = 0`, so a truncated answer looked
   complete. Now the shortfall the caller asked for (`min(max_rows, total) - returned`) is
   reported; a caller cap below the window still reports 0 drops (existing contract pinned).

## Decisions
* Denylist additions are surgical, not blanket: `pg_replication_*` reads such as
  `pg_replication_origin_progress` are refused too (prefix maintenance), which is the conservative
  side, and the allowed-peek test pins the narrowness.
* The ES dropped-rows fix keys off `hits.total` (exact because `track_total_hits: true`), not off
  the 10 000 constant, so a future window change keeps working.
* Live proofs were read-only: sqlplus `EXPLAIN PLAN` into the session GTT (what the adapter itself
  does, rows deleted after), `psql` catalog reads, and `curl` against the ES query endpoint. No
  loader was run, no container restarted, no world data modified.

## Deviations
none (no TASKS.md/DESIGN.md contract applies to this review lane)

## Dependencies
none

## Not verified
* **ES|QL row truncation — proven live, deliberately not fixed here (the reason this file is
  `partial`).** On the compose 8.15: `POST /_query` with `FROM mdqm-usage-events | KEEP event_id`
  returns exactly 1000 rows while `| STATS count(*)` says 5001 matched, with **no** cursor, no
  `is_partial`, no `fetch_size` ("unknown field") and no pragma ("only allowed in snapshot
  builds"). An ES|QL fragment matching >1000 rows is therefore silently truncated by the server and
  the adapter cannot detect or prevent it from inside the request — the fix needs a design
  decision (the fragment shape must carry its own `| LIMIT`, or a server ≥ the version that
  honours `fetch_size`/pragmas). Reachable only through hand-built `esql` fragments; the compiler
  never emits ES|QL.
* SQL Server `_MUTABILITY_STATS_SQL` sums `modification_counter` across *all* stats objects of a
  table (`GROUP BY t.object_id`); two stats objects with different `last_updated` reset points
  double-count rows changed and mix windows. Suspected wrong number; the current world has one
  stats object per table, so it is not demonstrable without writing to the shared container.
* Oracle `_partitions_total` counts `all_tab_partitions WHERE table_name = :1` with **no owner
  filter** — a same-named partitioned table in a second schema inflates `partitions_total`. The
  world has no such collision, and creating one means writing to the shared container.
* Oracle `parse_high_value` unconditionally `.replace(tzinfo=UTC)`s — a bound text carrying a
  non-UTC offset would be re-labelled instead of converted (the sibling readers in
  `postgresql_plan._bound_datetime` and `sqlserver._as_utc` convert correctly). Not reproducible
  without a `TIMESTAMP WITH [LOCAL] TIME ZONE` partition key, which the world does not have.
* Oracle `mine_queries` compares `last_active_time` (session timezone) against a naive-UTC window;
  the container runs `sessiontimezone = +00:00` so it is invisible here.
* Elastic `_collect_ranges` also collects list-shaped range specs of *other* fields into the time
  bound; unreachable through valid Query DSL.

## Plan issues
none
