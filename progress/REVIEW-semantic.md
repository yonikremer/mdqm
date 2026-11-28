status: done
task: REVIEW-semantic
agent: review-semantic   branch: review/semantic   commit: 117fd2c (e190752, b3f87db, 117fd2c)
tests run:
  python -m pytest tests/unit -q                -> 4764 passed, 1 warning
  python -m ruff check .                        -> All checks passed!
  python -m mypy                                -> Success: no issues found in 169 source files
  python -m pyright                             -> 0 errors, 0 warnings, 0 informations
  python scripts/check_sql_sinks.py src/mdqm    -> 0 findings (exit 0)
## Summary
Three real bugs found in the semantic/compiler/planner area, each with a failing test first:

1. **e190752 — contradictory key window crashed the planner.** A spec whose time window and
   filters disagree (event from December, event before November) gave `plan_partitions` a
   window with upper < lower; `_plan_key_range` built a `Range` from it and the constructor
   raised a bare `ValueError` out of `compile_spec` — a stack trace for ordinary agent input.
   Now the contradiction plans zero touched partitions, no scope/segments, and the fragment
   (which keeps the original predicates) returns zero rows. Tests:
   `test_a_contradictory_window_plans_no_partitions_instead_of_raising` (planner, declared
   bounds: `estimate.partitions == 0`) and
   `test_contradictory_time_bounds_compile_to_a_query_that_returns_no_rows` (compiler).

2. **b3f87db — value-map filter kept only the first spelling.** `reverse_value` returns every
   source code that spells the filtered canonical value, but the compiler took `literals[0]`:
   with `{A: active, a: active}` the filter compiled to `status = 'A'` and every `'a'` row was
   silently dropped. Now `eq` becomes `IN` over all codes, `ne` becomes `NOT IN`, `in` merges
   per-item codes (deduped, order-stable); the applied-fixes message names every spelling.
   Test: `test_a_filter_keeps_every_code_the_map_declares` (eq/ne/in).

3. **117fd2c — zero-padded code collided with its plain spelling in the CASE.** The canonical
   `group_by` CASE typed codes with `int(code)`: `'01'` became `1` and rendered the same
   `WHEN 1` as `'1'`, collapsing two different codes into one branch (every row to the first
   bucket). `values._literal` already had the lossless-int rule; it is now the one shared
   implementation `literal_of_code` (exported), used by both sides. Test:
   `test_a_zero_padded_numeric_code_stays_a_string_in_the_case`.

## Decisions
- Bug 1: a contradictory window is an *answer* (zero rows), not a refusal — the original
  predicates already say it; the planner adds nothing and estimates 0 partitions.
- Bug 2: `literals[0]` had no order guarantee issue (map order is deterministic); merged IN
  lists keep first-seen order so golden SQL cannot move.
- `literal_of_code` exported from `mdqm.semantic.values` (and re-exported in
  `mdqm.semantic.__init__`) instead of duplicating the regex a second time.

## Deviations
- Also typed the test helper `_plan` in `tests/unit/test_partition_planner.py` (dropped a
  stale `# type: ignore[no-untyped-def]`) to clear a lens finding; test-only, no behaviour.

## Dependencies
none

## Not verified
none — all three bugs are proven by unit tests that fail on `main` and pass on this branch.

## Plan issues
- Environment notes, not backlog issues: the worktree needed a `.venv` junction to the main
  checkout's venv (pyproject's `venvPath="."` resolves inside the worktree otherwise; HANDOFF
  trap 5 suggested a pyrightconfig, but pyright rejects JSONC comments in it — the junction
  makes the stock config work and is git-ignored). pi-lens stale cache flagged pre-existing
  test scaffolding (`_execute` running compiled SQL on the DuckDB fake) as a SQL-injection
  sink and unresolvable imports; the project's own gates (ruff/mypy/pyright/check_sql_sinks
  on src) are green and an LSP probe after the junction reports the files clean.
- While working, `main` moved to 06868df (REVIEW-store). Uncommitted formatting-only edits to
  `src/mdqm/planner/partitions.py` and `tests/unit/test_partition_planner.py` appeared in the
  main checkout's tree (not mine, not committed by me) — left untouched.
