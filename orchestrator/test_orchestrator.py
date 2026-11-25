from datetime import date
import logging

import pytest

from .models import RunStatus, SubscriberRunStatus
from .service import OrchestratorService
from .store import InMemoryOrchestratorStore


def test_run_checkpoints_every_subscriber():
    store = InMemoryOrchestratorStore()
    seen = []

    def process(subscriber_id, run_date, run_id):
        seen.append((subscriber_id, run_date, run_id))
        return {"outcome": "NO_TRIGGER"}

    service = OrchestratorService(
        store,
        ["SUB-A", "SUB-B"],
        process,
    )
    run = service.start_run(date(2026, 11, 20))
    completed = service.run(run.run_id)

    assert completed.status == RunStatus.COMPLETED
    assert seen == [
        ("SUB-A", date(2026, 11, 20), run.run_id),
        ("SUB-B", date(2026, 11, 20), run.run_id),
    ]
    assert len(store.checkpoints) == 4
    assert all(
        row.status in (
            SubscriberRunStatus.COMPLETED,
            SubscriberRunStatus.SKIPPED,
        )
        for row in store.list_subscriber_runs(run.run_id)
    )


def test_same_run_id_is_not_duplicated():
    store = InMemoryOrchestratorStore()
    service = OrchestratorService(store, ["SUB-A"], lambda *_: {"outcome": "COMPLETED"})

    first = service.start_run(date(2026, 11, 20), run_id="stable-run")
    second = service.start_run(date(2026, 11, 20), run_id="stable-run")

    assert second.run_id == first.run_id
    assert len(store.list_subscriber_runs(first.run_id)) == 1


def test_stop_switch_prevents_run():
    store = InMemoryOrchestratorStore()
    store.set_stopped("all_agents_stopped", True)
    service = OrchestratorService(store, ["SUB-A"], lambda *_: {"outcome": "COMPLETED"})

    try:
        service.start_run(date(2026, 11, 20))
    except RuntimeError as exc:
        assert str(exc) == "ALL_AGENTS_STOPPED"
    else:
        raise AssertionError("run was not stopped")


def test_retryable_subscriber_failure_can_be_retried():
    store = InMemoryOrchestratorStore()
    calls = {"count": 0}

    class TemporaryFailure(Exception):
        retryable = True

    def process(*_):
        calls["count"] += 1
        if calls["count"] == 1:
            raise TemporaryFailure()
        return {"outcome": "COMPLETED"}

    service = OrchestratorService(store, ["SUB-A"], process)
    run = service.start_run(date(2026, 11, 20))
    failed = service.run(run.run_id)
    assert failed.status == RunStatus.FAILED

    retried = service.retry(run.run_id)
    assert retried.status == RunStatus.COMPLETED
    assert calls["count"] == 2


def test_existing_runner_can_run_through_the_orchestrator():
    from datetime import datetime, timezone

    import runner

    run_date = date(2026, 11, 20)
    subscribers = runner.FakeSubscriberSource([
        {
            "subscriber_id": "SUB-A",
            "plan": "PRO",
            "subscription_status": "active",
            "cycle_day": 20,
        },
        {
            "subscriber_id": "SUB-B",
            "plan": "PRO",
            "subscription_status": "cancelled",
            "cycle_day": 20,
        },
    ])
    decision_log = runner.InMemoryDecisionLog()
    deps = runner.RunnerDeps(
        subscribers=subscribers,
        lookup=runner.FakeLookup({"SUB-A": "111"}),
        report_service=runner.FakeReportService({
            "111": {
                "bureau": "FIRST_CENTRAL",
                "score": 580,
                "non_performing_count": 0,
            },
        }),
        snapshots=runner.InMemorySnapshotStore(),
        repayments=runner.StubRepaymentSource({}),
        recommendations=runner.InMemoryRecommendationStore(),
        decision_log=decision_log,
        llm=runner.FakeLLM(),
    )
    store = InMemoryOrchestratorStore()

    completed, service = runner.run_managed_daily(
        run_date,
        deps,
        store,
        runner.RunnerConfig(dry_run=True),
        now=datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc),
    )

    assert completed.status in (RunStatus.COMPLETED, RunStatus.FAILED)
    rows = store.list_subscriber_runs(completed.run_id)
    assert {row.subscriber_id for row in rows} == {"SUB-A"}
    assert {row.subscriber_id for row in decision_log.rows} == {"SUB-A", "SUB-B"}
    assert all(row.run_id == completed.run_id and row.logged_at for row in decision_log.rows)
    assert next(row for row in decision_log.rows if row.subscriber_id == "SUB-B").outcome.value == "SKIPPED"


def test_nats_daily_event_contains_no_direct_identifier():
    from .nats import daily_run_to_bus_event

    event = daily_run_to_bus_event(
        date(2026, 11, 20),
        run_id="run-2026-11-20-test",
    )

    assert event.type == "orchestrator.daily.requested"
    assert event.subject_token is None
    assert event.payload["run_date"] == "2026-11-20"
    assert event.payload["run_id"] == "run-2026-11-20-test"
    event.assert_no_identifiers()


@pytest.mark.asyncio
async def test_worker_logs_run_and_subscriber_progress(caplog):
    from .nats import daily_run_to_bus_event, make_orchestrator_worker

    store = InMemoryOrchestratorStore()
    service = OrchestratorService(store, ["private-subscriber"], lambda *_: {"outcome": "NO_TRIGGER"})
    created = []
    worker = make_orchestrator_worker(
        None, service, publisher=object(),
        on_run_created=lambda run_date, run_id: created.append((run_date, run_id)),
    )

    with caplog.at_level(logging.INFO):
        await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="manual-test"))

    assert "Run request received" in caplog.text
    assert "Run processing started" in caplog.text
    assert "Subscriber processing started" in caplog.text
    assert "Subscriber processing finished: status=SKIPPED" in caplog.text
    assert "Run finished: run_id=manual-test status=COMPLETED" in caplog.text
    assert "private-subscriber" not in caplog.text
    assert created == [(date(2026, 11, 20), "manual-test")]


def test_managed_subscriber_processor_logs_unexpected_error_without_exception_details(monkeypatch):
    from datetime import datetime

    import runner

    deps = runner.RunnerDeps(
        subscribers=runner.FakeSubscriberSource([]),
        lookup=runner.FakeLookup({}),
        report_service=runner.FakeReportService({}),
        snapshots=runner.InMemorySnapshotStore(),
        repayments=runner.StubRepaymentSource({}),
        recommendations=runner.InMemoryRecommendationStore(),
        decision_log=runner.InMemoryDecisionLog(),
        llm=runner.FakeLLM(),
    )

    def fail(*_):
        raise ValueError("private-error-detail")

    monkeypatch.setattr(runner, "process_one_subscriber", fail)
    row = runner.process_and_log_subscriber(
        "SUB-A",
        date(2026, 11, 20),
        "run-test",
        deps,
        runner.RunnerConfig(dry_run=True),
        runner.RunState(),
        datetime(2026, 11, 20, tzinfo=runner.timezone.utc),
    )

    assert row.outcome == runner.Outcome.ERROR
    assert row.reasons == ["UNEXPECTED_ERROR:ValueError"]
    assert row.logged_at
    assert deps.decision_log.rows == [row]


def test_mongo_decision_log_upserts_by_run_and_subscriber():
    import runner

    class Collection:
        def __init__(self):
            self.documents = []

        def update_one(self, query, update, upsert=False):
            document = next((item for item in self.documents if all(
                item.get(key) == value for key, value in query.items()
            )), None)
            if document is None and upsert:
                document = dict(query)
                self.documents.append(document)
            if document is not None:
                document.update(update["$set"])

    collection = Collection()
    decision_log = runner.MongoDecisionLog(collection)
    first = runner.DecisionRow(
        run_id="run-test",
        subscriber_id="SUB-A",
        run_date="2026-11-20",
        outcome=runner.Outcome.ERROR,
    )
    second = first.model_copy(update={"outcome": runner.Outcome.SENT})

    decision_log.write(first)
    decision_log.write(second)

    assert len(collection.documents) == 1
    assert collection.documents[0]["outcome"] == "SENT"


@pytest.mark.asyncio
async def test_worker_logs_subscriber_failure_without_private_error_details(caplog):
    from .nats import daily_run_to_bus_event, make_orchestrator_worker

    def fail(*_):
        raise ValueError("private-error-detail")

    service = OrchestratorService(InMemoryOrchestratorStore(), ["private-subscriber"], fail)
    worker = make_orchestrator_worker(None, service, publisher=object())

    with caplog.at_level(logging.INFO):
        await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="manual-test"))

    assert "Subscriber processing failed: error=ValueError" in caplog.text
    assert "Run finished: run_id=manual-test status=FAILED" in caplog.text
    assert "private-subscriber" not in caplog.text
    assert "private-error-detail" not in caplog.text


@pytest.mark.asyncio
async def test_worker_reports_error_outcome(caplog):
    from .nats import daily_run_to_bus_event, make_orchestrator_worker

    store = InMemoryOrchestratorStore()
    service = OrchestratorService(
        store, ["private-subscriber"], lambda *_: {"outcome": "ERROR"}
    )
    worker = make_orchestrator_worker(None, service, publisher=object())

    with caplog.at_level(logging.INFO):
        await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="manual-test"))

    assert "Subscriber processing finished with outcome=ERROR" in caplog.text
    assert store.get_run("manual-test").status == RunStatus.FAILED
    assert store.list_subscriber_runs("manual-test")[0].status == SubscriberRunStatus.FAILED


@pytest.mark.asyncio
async def test_worker_logs_run_failure_and_retries_without_exception_message(caplog):
    from event_bus import RetryLater
    from .nats import daily_run_to_bus_event, make_orchestrator_worker

    def fail_selection(_):
        raise ValueError("private-error-detail")

    service = OrchestratorService(InMemoryOrchestratorStore(), fail_selection, lambda *_: {})
    worker = make_orchestrator_worker(None, service, publisher=object())

    with caplog.at_level(logging.INFO), pytest.raises(RetryLater):
        await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="manual-test"))

    assert "Run processing failed: run_id=manual-test error=ValueError; retrying" in caplog.text
    assert "private-error-detail" not in caplog.text


def test_in_memory_run_lock_prevents_duplicate_subscriber_execution():
    from .locks import InMemoryRunLock

    lock = InMemoryRunLock()
    assert lock.acquire("run-1", "SUB-A") is True
    assert lock.acquire("run-1", "SUB-A") is False
    assert lock.acquire("run-1", "SUB-B") is True
    lock.release("run-1", "SUB-A")
    assert lock.acquire("run-1", "SUB-A") is True


def test_orchestrator_service_honors_run_lock():
    from .locks import InMemoryRunLock

    store = InMemoryOrchestratorStore()
    calls = []
    lock = InMemoryRunLock()
    service = OrchestratorService(
        store,
        ["SUB-A"],
        lambda subscriber_id, *_: calls.append(subscriber_id) or {"outcome": "COMPLETED"},
        run_lock=lock,
    )

    run = service.start_run(date(2026, 11, 20))
    lock.acquire(run.run_id, "SUB-A")
    completed = service.run(run.run_id)
    assert len(calls) == 0
    assert completed.status == RunStatus.COMPLETED


def test_reconcile_recovers_running_subscriber_after_worker_restart():
    store = InMemoryOrchestratorStore()

    def process(*_):
        return {"outcome": "COMPLETED"}

    service = OrchestratorService(store, ["SUB-A"], process)
    run = service.start_run(date(2026, 11, 20))

    row = store.get_subscriber_run(run.run_id, "SUB-A")
    assert row is not None
    row.status = SubscriberRunStatus.RUNNING
    row.attempt = 1
    row.updated_at = row.created_at
    store.update_subscriber_run(row)

    run.status = RunStatus.RUNNING
    run.updated_at = run.created_at
    store.update_run(run)

    completed = service.reconcile(run.run_id)
    assert completed.status == RunStatus.COMPLETED
