status: done
task: REVIEW-server
agent: pi (review-server worktree)   branch: review/server   commits: 4b97ba8, 2d377f3, plus this ledger
tests run:
  `.venv/Scripts/python.exe -m ruff check .` -> All checks passed
  `.venv/Scripts/python.exe -m mypy` -> Success: no issues found in 169 source files
  `.venv/Scripts/python.exe -m pyright` -> 0 errors, 0 warnings (worktree-only `pyrightconfig.json`,
    untracked, per HANDOFF trap 5; not committed)
  `.venv/Scripts/python.exe -m pytest tests/unit -q` -> 4761 passed, 1 warning (4758 baseline + 3 new)
  `scripts/check_sql_sinks.py src/mdqm` -> exit 0, no findings

## Summary

Two real bugs found, each reproduced by a failing test first (all in
`tests/unit/test_review_server.py`), then fixed, then green.

1. **A half-open breaker could be wedged closed for ever by a refusal that never reached the
   source.** `Governor.execute` grants the one half-open trial in `CircuitBreaker.ensure_closed`,
   but only `_drain`'s outcome resolved it. A quota exhaustion or a slot-wait timeout — both
   raised between the grant and the first batch — escaped without reporting anything, so
   `trial_in_flight` stayed True and every later call to a healthy source was refused
   `SOURCE_UNAVAILABLE` for the life of the process. Tests:
   `test_a_refusal_before_the_source_does_not_wedge_a_half_open_breaker`,
   `test_a_slot_wait_timeout_before_the_source_also_releases_the_trial` (both failed on main with
   `SOURCE_UNAVAILABLE`). Fix: `_run_slot` tracks whether the source was reached; before that
   point the granted trial is returned via the new idempotent `CircuitBreaker.drop_trial`
   (no failure counted, no breaker opened).

2. **The job registry held every finished job's outcome in memory for ever.**
   `JobRegistry._entries` had no eviction, so each completed `mode="async"` job's
   `JobOutcome` (summary + sample) accumulated for the life of the server. Test:
   `test_finished_job_outcomes_do_not_accumulate_for_ever`. Fix: a bounded finished-entry cap
   (`DEFAULT_MAX_FINISHED = 256`, constructor `max_finished`), oldest evicted first; an evicted
   job's poll falls back to the row's durable `result_handle`, which is exactly the documented
   restart behaviour (`outcome()` already returns None then).

## Decisions

* `drop_trial` instead of `record_failure` on the pre-source refusal paths: a slot-wait timeout
  or an exhausted quota is the caller's/server's state, not the source's health, so counting it
  as a breaker failure would open the breaker on busy-server moments. The trial is returned, the
  failure count untouched. One trial at a time is still preserved (the dropped trial makes the
  next call re-grantable, not parallel).
* Eviction is newest-kept-first by start order (dict insertion order), cap 256: enough that any
  realistic polling pattern still finds its outcome in memory, small enough that the leak is gone.
  Evicting finished entries only; live entries are never touched, so the `max_jobs` ceiling and
  the reap logic are unaffected.

## Deviations

none (both fixes are inside `src/mdqm/governor/` and `src/mdqm/server/`).

## Dependencies

none.

## Not verified

* Nothing here was run against the live Docker stack: both fixes are pure in-process logic and
  the unit tests drive them with a scripted clock and a throwaway SQLite.

## Suspected / proven but not fixed (left alone, outside this area)

* **`cancel: true` never reaches a federated job's sources** (`mode="async"` over a cross-source
  spec). `_prepare_spec` builds the federated job's `run` as
  `lambda hooks: run_federated(...)` and drops `hooks`; `run_federated` has no hooks parameter;
  `FederatedExecutor.execute(plan, user=...)` (src/mdqm/executor/federate.py) accepts neither
  `progress` nor `cancelled`, so the per-step `governor.execute` calls run with both None. The
  registry's stop event is therefore never consulted: the sources run to completion, and the
  completed run is then reported `cancelled` (because `_work` sees the event). Proven by code
  reading; the fix is a one-parameter API change in `executor/federate.py`, which is outside this
  review's area. Not committed as a test (the gate must stay green).
* **`_run` fetches the whole table back out of the result store even when there is no fragment
  cache** (`query.py`, the line `table = services.governor.store.table(...)` runs
  unconditionally). In the no-cache case it is a wasted lookup; with a cache, a concurrent
  eviction between `put` and `table()` could raise an uncaught `HandleNotFound`. Could not
  construct a natural repro (the window is microseconds and the default store keeps 64 handles),
  so per the method rules nothing was changed.

## Added by the orchestrator after the agent's report

The same wedge had a third door the agent left open: `Governor.execute` swallows
`GovernorCancelled` without touching the breaker (a cancellation is not a source failure — true),
but that also left a granted half-open trial **in flight**, so the next call to that healthy source
was refused `SOURCE_UNAVAILABLE` for the life of the process. Reproduced in
`test_a_cancelled_call_does_not_wedge_a_half_open_breaker` (red before the fix), fixed with
`self._breaker.drop_trial(source)` in that branch: no verdict, so the trial is returned rather than
counted. Commit `984945a`.
