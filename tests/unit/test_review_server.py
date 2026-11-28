"""Review tests for the server/governor area: bugs found and fixed, one test each.

Each test here exists because the behaviour was wrong on ``main``; see
``progress/REVIEW-server.md`` for the ledger.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from typing import Final

import pyarrow as pa
import pytest

from mdqm.errors import ErrorCode
from mdqm.governor import (
    Admission,
    AdmissionPolicy,
    BreakerPolicy,
    BreakerState,
    CircuitBreaker,
    Governor,
    GovernorCancelled,
    GovernorRefusal,
    Quota,
    QuotaPolicy,
)
from mdqm.models import Fragment, Limits
from mdqm.testing.fake_adapter import FakeAdapter

EXEC_TS: Final = datetime(2026, 1, 1, tzinfo=UTC)


class ScriptedClock:
    """A clock that moves only when the test moves it (same contract as test_governor's)."""

    def __init__(self, *, mono: float = 0.0) -> None:
        self._mono = mono
        self._wall = EXEC_TS
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._mono

    def now(self) -> datetime:
        with self._lock:
            return self._wall

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._mono += seconds
            self._wall += timedelta(seconds=seconds)


def _fragment() -> Fragment:
    return Fragment(
        source="fake", dialect="duckdb", sql="SELECT * FROM t", tables=("t",), exec_ts=EXEC_TS
    )


def _limits() -> Limits:
    return Limits(timeout_s=5.0, max_rows=100, max_bytes=1_000_000, max_partitions=8)


def _governor(
    inner: FakeAdapter,
    *,
    clock: ScriptedClock,
    breaker: CircuitBreaker,
    quota: Quota | None = None,
) -> Governor:
    return Governor(
        {"fake": inner},
        admission=Admission(AdmissionPolicy(max_wait_s=30.0), clock=clock),
        quota=quota,
        breaker=breaker,
        clock=clock,
    )


def test_a_refusal_before_the_source_does_not_wedge_a_half_open_breaker() -> None:
    """A half-open trial granted and then refused before the source (quota here) must return.

    The bug: ``Governor.execute`` granted the trial (``ensure_closed`` moved the breaker to
    ``HALF_OPEN`` with ``trial_in_flight=True``) and only ``_drain``'s outcome ever resolved it.
    A quota refusal (or a slot-wait timeout) between the two raised without reporting anything,
    so ``trial_in_flight`` stayed True and every later call to a healthy source was refused
    ``SOURCE_UNAVAILABLE`` for the life of the process.
    """
    clock = ScriptedClock()
    breaker = CircuitBreaker(BreakerPolicy(failure_threshold=2, cooldown_s=30.0), clock=clock)
    # Spend the quota before the breaker opens, so the first post-cooldown call is refused on
    # quota before the source is touched (quota is spent after the slots, before the drain).
    quota = Quota(QuotaPolicy(max_queries=2, window_s=60.0), clock=clock)
    governor = _governor(
        FakeAdapter(name="fake", tables={"t": pa.table({"n": [1, 2, 3]})}),
        clock=clock,
        breaker=breaker,
        quota=quota,
    )
    quota.consume("alice")
    quota.consume("alice")
    breaker.record_failure("fake")
    breaker.record_failure("fake")
    assert breaker.report("fake").state is BreakerState.OPEN

    clock.advance(31)  # the cooldown has passed: the next call owns the trial
    with pytest.raises(GovernorRefusal) as caught:
        governor.execute(source="fake", user="alice", fragment=_fragment(), limits=_limits())
    assert caught.value.response.code == ErrorCode.QUOTA_EXCEEDED.value

    # A fresh user with quota left, against a healthy source: this must succeed. On the bug it
    # was refused SOURCE_UNAVAILABLE for ever, because the abandoned trial was never released.
    outcome = governor.execute(source="fake", user="bob", fragment=_fragment(), limits=_limits())
    assert outcome.report.rows == 3
    assert breaker.report("fake").state is BreakerState.CLOSED


def test_a_slot_wait_timeout_before_the_source_also_releases_the_trial() -> None:
    """Same wedge through the admission path: a slot-wait timeout must give the trial back."""
    clock = ScriptedClock()
    breaker = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=10.0), clock=clock)
    breaker.record_failure("fake")
    assert breaker.report("fake").state is BreakerState.OPEN
    clock.advance(11)

    admission = Admission(AdmissionPolicy(max_wait_s=0.0, per_source=1), clock=clock)
    governor = Governor(
        {"fake": FakeAdapter(name="fake", tables={"t": pa.table({"n": [1]})})},
        admission=admission,
        breaker=breaker,
        clock=clock,
    )
    # Someone else holds the only per-source slot, so the trial caller cannot get in.
    with admission.hold(source="fake", user="blocker"):
        with pytest.raises(GovernorRefusal) as caught:
            governor.execute(source="fake", user="alice", fragment=_fragment(), limits=_limits())
        assert caught.value.response.code == ErrorCode.QUOTA_EXCEEDED.value

    # The slot is free again and the source is healthy: the trial must be re-grantable.
    outcome = governor.execute(source="fake", user="alice", fragment=_fragment(), limits=_limits())
    assert outcome.report.rows == 1


def test_finished_job_outcomes_do_not_accumulate_for_ever(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The registry keeps a bounded number of finished outcomes; older ones fall back to the row.

    The bug: ``JobRegistry._entries`` never dropped a finished job, so every summary and sample a
    job ever produced stayed in memory for the life of the server process.
    """
    from mdqm.server.jobs import JobOutcome, JobRegistry
    from mdqm.store.db import Store as _Store
    from mdqm.store.jobs import QueryJobStore

    metadata = _Store(tmp_path / "meta.sqlite")
    metadata.initialize()
    registry = JobRegistry(QueryJobStore(metadata), max_finished=2)
    finished: list[str] = []
    for index in range(5):
        job = registry.start(
            user_id="alice",
            source="billing",
            work=lambda hooks, index=index: JobOutcome(
                result_handle=f"h_{index}", rows_total=index, sample=({"n": index},)
            ),
        )
        assert registry.wait(job.query_id)
        finished.append(job.query_id)
    assert len(registry._entries) == 2  # bounded, not 5
    # The newest outcomes are still served from memory...
    newest = registry.outcome(finished[-1], owner="alice")
    assert newest is not None and newest.result_handle == "h_4"
    # ...the evicted ones fall back to the row's durable handle, like after a restart.
    oldest = registry.outcome(finished[0], owner="alice")
    assert oldest is None
    progress = registry.status(finished[0], owner="alice")
    assert progress is not None
    assert progress.state.value == "done"
    assert progress.result_handle == "h_0"
    assert progress.rows_total == 0


def test_a_cancelled_call_does_not_wedge_a_half_open_breaker() -> None:
    """A trial that was cancelled got no verdict from the source, so the trial must be returned.

    Same wedge as the two refusals above, one path further in: the trial is granted, the source is
    actually read, and the caller cancels mid-stream. ``GovernorCancelled`` deliberately does not
    count as a source failure (the source is fine), but it also never resolved ``trial_in_flight``,
    so the next call to that healthy source was refused ``SOURCE_UNAVAILABLE`` for the life of the
    process -- a cancel that killed a source for everybody.
    """
    clock = ScriptedClock()
    breaker = CircuitBreaker(BreakerPolicy(failure_threshold=1, cooldown_s=10.0), clock=clock)
    breaker.record_failure("fake")
    assert breaker.report("fake").state is BreakerState.OPEN
    clock.advance(11)  # the cooldown passed: the next call owns the trial

    governor = _governor(
        FakeAdapter(name="fake", tables={"t": pa.table({"n": [1, 2, 3]})}),
        clock=clock,
        breaker=breaker,
    )
    with pytest.raises(GovernorCancelled):
        governor.execute(
            source="fake",
            user="alice",
            fragment=_fragment(),
            limits=_limits(),
            cancelled=lambda: True,
        )

    # The source answered nothing either way, so the breaker must still be willing to try it.
    outcome = governor.execute(source="fake", user="alice", fragment=_fragment(), limits=_limits())
    assert outcome.report.rows == 3
