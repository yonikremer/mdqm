status: done
task: REVIEW-store
agent: review-store   branch: review/store   commit: f9528d5 (plus 59204c4, ec33da7, 9f181bd)
tests run: `python -m pytest tests/unit -q` → 4763 passed (baseline before fixes: 4758 passed);
`python -m ruff check .` → All checks passed!; `python -m mypy` → no issues in 169 source files;
`python -m pyright` → 0 errors, 0 warnings (run from the main checkout over the four changed
worktree files; a bare worktree run cannot resolve the venv — HANDOFF §10 trap 5, config deleted
afterwards and never committed).
## Summary
Code review of cache/, store/, review/, pipeline/, context/. Four real bugs found, each proven by a
failing test first, then fixed:
1. `store/audit.py` — a second `purge()` reported `purged_rows` as the last purged *id* (an
   absolute row id), not the number of rows it actually removed: after a first purge of 3 rows, a
   second purge of 3 more reported 6. The checkpoint row's `purged_rows` column and the log line had
   the same off-by-checkpoint error. Fixed by subtracting the previous checkpoint id.
2. `cache/segments.py` — `lookup()` reported the ratio TTL for a *sealed* segment while the rule
   actually applied is `max_ttl` (tail: `min_ttl`). A HIT could contradict its own verdict
   (`age=2d > ttl=7.4h` while `status=HIT`) and a stale reason named a bound never in force.
   Fixed: the reported ttl is now the one the freshness rule applies.
3. `store/sizes.py` — `SizeStore.record` stored `captured_at` verbatim, and `latest_all()` /
   `captures()` order captures by the stored ISO *text*: a `+02:00` capture (10:00 UTC) sorted as
   newer than an 11:00 UTC capture, so the newest measurement could be hidden. Fixed by normalising
   to UTC at the write edge (and refusing naive instants).
4. `review/digest.py` — the Hebrew omission line read "…הצעות ממתינות ממתינות…" ("pending pending"),
   a duplicated word in user-facing output.
## Decisions
- The audit checkpoint's `purged_rows` column is now "rows removed by that purge" (nothing reads it
  programmatically; the value was previously the raw id).
- Sealed-segment lookup reports `max_ttl` and tail-segment lookup reports `min_ttl`; `ttl_for` is no
  longer called by `lookup` (the ratio rule never applies to a stored segment's verdict).
## Deviations
none
## Dependencies
none
## Not verified
none (all four fixes are unit-proven; no integration surface touched)
## Plan issues
- `SegmentLookup.ttl` had no consumer in `src` — only the reason text — which is why the wrong TTL
  was never caught by a test.
- pyright cannot run bare inside a worktree (imports unresolvable even with a local
  `pyrightconfig.json` with absolute `venvPath`/`pythonPath`); the gate passed by running pyright
  from the main checkout against the four changed files explicitly.
