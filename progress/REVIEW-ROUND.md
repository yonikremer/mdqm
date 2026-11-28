status: done
task: code review round (four reviewers, one model, four areas)
agent: pi + four subagents (glm-5.3-flash)   branch: main   commit: the commit that adds this file
tests run: `scripts/check.py` -> all checks passed (ruff, mypy, pyright, unit);
  `pytest tests/integration --require-services -q` -> see the commit's run.

## Summary
Four reviewers worked disjoint areas in their own worktrees and each had to reproduce a bug with a
failing test before touching code. Thirteen real bugs were fixed; every one is listed in the area's own
ledger (`progress/REVIEW-server.md`, `REVIEW-store.md`, `REVIEW-semantic.md`, `REVIEW-adapters.md`).

The highest-consequence finds were not arithmetic but *silence*:

* a **guard hole**: functions that mutate a PostgreSQL cluster permanently
  (`pg_stat_statements_reset`, `pg_replication_slot_advance`, `pg_logical_slot_get_changes`,
  `pg_notify`, `setseed`, `brin_summarize_*`, `gin_clean_pending_list`) parse as ordinary SELECTs, so
  they reached the driver. One of them wipes the query store the mining adapter reads.
* **Oracle reported a full partition scan as proven pruning** (`PARTITION RANGE | ALL` carries numeric
  `PSTART=1` and the `PSTOP` sentinel `1048575`, which the old "both numeric" test scored as pruned).
* **Elasticsearch hid rows** the server's result window never returned (`dropped_rows` stayed 0).
* a **value-map filter dropped a spelling**: `{A: active, a: active}` compiled `status = 'A'` and lost
  every `'a'` row.
* a **zero-padded code** `'01'` became the number 1 and collided with `'1'` in the `group_by` CASE.

## Fixes added on top of the agents' work
* **A cancel wedged the half-open breaker** (third door to the same bug the server reviewer fixed for
  quota and slot refusals): `GovernorCancelled` also left the trial in flight, so one caller's stop
  button made a *healthy* source refuse everybody until restart. Reproduced red-first in
  `tests/unit/test_review_server.py`, fixed with `drop_trial` in that branch.
* **A cancel did not reach a federated job at all** (found by the server reviewer, left open because it
  crosses lanes): `FederatedExecutor.execute` now takes `cancelled`/`progress`, threads them into every
  step's governor call and checks the stop between steps. Two tests in `tests/unit/test_executor.py`.
* **A latent wrong answer was closed**: the semantic reviewer's `eq -> IN` fix also made an *ordering*
  op over a multi-spelling value compile to `IN (...)` -- an answer to a question nobody asked. That
  path is already blocked by the categorical guard above it, so the fallback is now an explicit refusal
  and a test pins the guard that keeps it unreachable.

## Decisions
* **A reviewer's fix is not trusted because its tests are green.** Each branch was re-run here
  (ruff/mypy/pyright/unit) and the diffs read before merging, which is how the ordering-op regression
  and the cancel wedge were caught.
* **Reported-but-unfixed is a valid outcome.** The reviewers wrote suspected issues as "not proven"
  rather than patching: SQL Server double-counted `modification_counter`, Oracle `partitions_total`
  without an owner filter, Oracle `parse_high_value` re-labeling offsets as UTC, Oracle
  `mine_queries` comparing a session-timezone timestamp to a UTC window, `_collect_ranges` reading
  other fields' list specs. Each needs a write or a specific schema to prove, and neither is available
  read-only here.
* **ES|QL truncation stays open by design**: `POST /_query` returns exactly 1000 rows with no cursor,
  no `is_partial`, and `fetch_size` rejected on 8.15. The adapter cannot detect or prevent it from
  inside the request, so it needs a product decision (a mandatory `| LIMIT` in the fragment) rather
  than a workaround. Only reachable through hand-built ES|QL fragments; the compiler never emits it.

## Deviations
none in the code. One process deviation is recorded under Not verified.

## Dependencies
none

## Not verified
* **The venv was damaged and then repaired.** Removing a merged worktree that carried a `.venv`
  *junction* to `C:\Users\yonik\mdqm\.venv` recursed through the junction and deleted real
  site-packages (`annotated_types`, `cffi`, `cryptography`, `certifi`, `charset-normalizer`, mypy's
  mypyc module). Fixed with `pip install -e ".[dev]"` plus force-reinstalls; `pip check` is clean and
  the full gate passes again. One integration run in that window failed with 11 errors that were all
  `ssl.py`/`cafile` symptoms of the missing `certifi` -- not code. Lesson for the next session: a
  worktree's `.venv` junction must be removed with the junction, never by deleting the worktree.
* The reviewers' suspicious list above is unproven, not disproven.

## Plan issues
* Four parallel reviewers on one repo works, but two hazards have to be handled by the orchestrator:
  one agent committed to `main` and reset it (reflog showed the restore, nothing lost), and a
  formatting pass left unrelated files dirty in the main checkout. Both are the kind of thing
  `scripts/integrate.py` exists to prevent; a review round should go through it too.
