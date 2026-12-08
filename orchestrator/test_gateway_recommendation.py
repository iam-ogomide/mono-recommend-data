import asyncio
import json
import threading
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import runner
from agents.recommendation.agent import GOLDEN, ScriptedLLM
from core import TriggerCode, TriggerFacts
from model_gateway.gateway import GatewayHTTPClient, MemorySink, ModelGateway, make_server
from .models import RunStatus, SubscriberRunStatus
from .nats import daily_run_to_bus_event, make_orchestrator_worker
from .recommendation import GatewayRecommendationWriter
from . import run_worker
from .service import OrchestratorService
from .store import InMemoryOrchestratorStore
from subscriber import make_mongo_source, select_subscribers


def test_existing_data_model_metering_records_each_attempt_and_run_audit():
    from audit_logs.audit_log import AuditLog, AuditQuery, InMemoryAuditStore
    from orchestrator.observability import WorkflowObservability

    class Usage:
        def __init__(self):
            self.rows = []

        def record(self, event, run_id, token, plan):
            self.rows.append((event.copy(), run_id, token, plan))

    audit = AuditLog(InMemoryAuditStore())
    usage = Usage()
    observer = WorkflowObservability(audit, usage)
    model = ScriptedLLM(["not json", '{"answer":"ok"}', '{"verdict":"pass","reasons":[]}'])
    samples = iter([1.0, 1.5, 2.0, 2.7, 3.0, 3.9])
    gw = ModelGateway(model, sink=observer, cpu_meter=lambda: next(samples))
    token = "subtok_" + "ab12" * 6
    with observer.subscriber("test-run", token, "PRO"):
        gw.client("recommendation").complete("system", "first")
        gw.client("recommendation").complete("system", "previous reply was rejected")
        gw.client("reviewer").complete("system", "second")
    observer.run_finished("test-run", "COMPLETED")

    assert [row[0]["agent"] for row in usage.rows] == ["recommendation", "recommendation", "reviewer"]
    assert usage.rows[0][0]["reason"] == "local_invalid_json"
    assert all(row[1:] == ("test-run", token, "PRO") for row in usage.rows)
    assert [row[0]["cpu_seconds"] for row in usage.rows] == pytest.approx([0.5, 0.7, 0.9])
    records = audit.query(AuditQuery(run_id="test-run", newest_first=False))
    assert [record.action for record in records] == ["model_gateway", "model_gateway", "model_gateway", "run_finished"]
    assert all(record.subject == token for record in records[:3])
    assert audit.verify().ok


def test_failed_model_attempt_is_metered_with_unknown_tokens():
    from audit_logs.audit_log import AuditLog, InMemoryAuditStore
    from model_gateway.gateway import Unavailable
    from orchestrator.observability import WorkflowObservability

    class Usage:
        def __init__(self):
            self.events = []

        def record(self, event, run_id, token, plan):
            self.events.append(event.copy())

    usage = Usage()
    observer = WorkflowObservability(AuditLog(InMemoryAuditStore()), usage)
    samples = iter([10.0, 10.25])
    gw = ModelGateway(ScriptedLLM([]), sink=observer, cpu_meter=lambda: next(samples))
    with observer.subscriber("test-run", "subtok_" + "ab12" * 6, "PRO"):
        with pytest.raises(Unavailable):
            gw.client("recommendation").complete("system", "test")
    assert len(usage.events) == 1
    assert usage.events[0]["ok"] is False
    assert usage.events[0]["latency_ms"] >= 0
    assert usage.events[0]["cpu_seconds"] == 0.25
    assert "input_tokens" not in usage.events[0]


def test_meter_and_workflow_audit_failures_warn_and_do_not_stop_model(caplog):
    import psycopg
    from audit_logs.audit_log import AuditLog, InMemoryAuditStore
    from orchestrator.observability import WorkflowObservability

    class BrokenAudit(InMemoryAuditStore):
        def append(self, build):
            raise RuntimeError("unavailable")

    class BrokenUsage:
        def record(self, event, run_id, token, plan):
            raise psycopg.OperationalError("unavailable")

    observer = WorkflowObservability(AuditLog(BrokenAudit()), BrokenUsage())
    gw = ModelGateway(ScriptedLLM(['{"answer":"ok"}']), sink=observer)
    with observer.subscriber("test-run", "subtok_" + "ab12" * 6, "PRO"):
        assert gw.client("recommendation").complete("system", "test").text
    observer.run_finished("test-run", "COMPLETED")
    assert "Model usage record missing" in caplog.text
    assert "Workflow audit record missing" in caplog.text


def test_model_usage_writes_measurement_and_cost_receipt_together():
    from cost_tracker.model_usage import PostgresModelUsage

    class Connection:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, sql, values):
            self.queries.append((sql, values))

    conn = Connection()
    usage = PostgresModelUsage(lambda: conn)
    event = {
        "event_id": "event-1", "ts": "2026-11-20T09:00:00+00:00",
        "agent": "recommendation", "model_version": "granite-4.2-3b-Q4_K_M",
        "route": "local", "ok": True, "reason": "default",
        "input_tokens": 10, "output_tokens": 5, "latency_ms": 1500, "cpu_seconds": 2.5,
    }
    token = "subtok_" + "ab12" * 6
    usage.record(event, "test-run", token, "PRO")
    assert conn.queries[0][1] == (
        "event-1", event["ts"], "test-run", token, "recommendation",
        event["model_version"], "local", True, "default", 10, 5, 1500, 2.5,
    )
    assert "ON CONFLICT (event_id) DO NOTHING" in conn.queries[0][0]
    receipt = json.loads(conn.queries[1][1][1])
    assert (receipt["event_id"], receipt["quantity"], receipt["unit"], receipt["plan"], receipt["run_id"]) == (
        "event-1", 2.5, "cpu_seconds", "PRO", "test-run",
    )
    with pytest.raises(ValueError, match="token"):
        usage.record(event, "test-run", "08031234567", "PRO")


def test_external_usage_creates_separate_priced_token_receipts():
    from cost_tracker.model_usage import PostgresModelUsage
    from cost_tracker.pricing import load_prices, price_event
    from cost_tracker.usage_event import UsageEvent

    class Connection:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, values):
            self.queries.append((sql, values))

    conn = Connection()
    event = {
        "event_id": "event-1", "ts": "2026-11-20T09:00:00+00:00",
        "agent": "reviewer", "model_version": "gemini-test",
        "route": "external", "ok": True, "reason": "after:local_error:RuntimeError",
        "input_tokens": 2000, "output_tokens": 500, "latency_ms": 1500,
    }
    usage = PostgresModelUsage(lambda: conn)
    usage.record(event, "test-run", "subtok_" + "ab12" * 6, "standard")
    receipts = [UsageEvent.model_validate_json(values[1]) for sql, values in conn.queries
                if "INSERT INTO model_usage_outbox" in sql]
    assert [(r.event_id, r.item, r.quantity) for r in receipts] == [
        ("event-1-input", "external-llm:input", 2000),
        ("event-1-output", "external-llm:output", 500),
    ]
    assert [str(price_event(r, load_prices(), 1500)["cost_ngn"]) for r in receipts] == [
        "9.0000", "11.2500",
    ]
    assert all(r.run_id == "test-run" and r.agent == "reviewer" for r in receipts)


def test_external_missing_token_counts_are_not_priced_as_zero(caplog):
    from cost_tracker.model_usage import PostgresModelUsage

    class Connection:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, values):
            self.queries.append((sql, values))

    conn = Connection()
    event = {
        "event_id": "event-1", "ts": "2026-11-20T09:00:00+00:00",
        "agent": "reviewer", "model_version": "gemini-test",
        "route": "external", "ok": False, "reason": "external_error:RuntimeError",
        "input_tokens": None, "output_tokens": None,
    }
    PostgresModelUsage(lambda: conn).record(event, "test-run", "subtok_" + "ab12" * 6, "standard")
    assert len(conn.queries) == 1
    assert "input token count unavailable" in caplog.text
    assert "output token count unavailable" in caplog.text


def test_gemini_missing_usage_metadata_is_not_treated_as_zero():
    from types import SimpleNamespace
    from agents.recommendation.agent import GeminiClient

    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kwargs: SimpleNamespace(text='{"ok":true}', usage_metadata=None)
    ))
    sink = MemorySink()
    gateway = ModelGateway(ScriptedLLM([]), GeminiClient("gemini-test", client=client), sink)
    gateway.client("recommendation").complete("system", "synthetic input")
    assert sink.events[-1]["route"] == "external"
    assert sink.events[-1]["input_tokens"] is None
    assert sink.events[-1]["output_tokens"] is None


def test_synthetic_fallback_persists_gemini_usage_with_thinking_tokens():
    from types import SimpleNamespace
    from agents.recommendation.agent import GeminiClient
    from cost_tracker.model_usage import PostgresModelUsage
    from cost_tracker.usage_event import UsageEvent
    from orchestrator.observability import WorkflowObservability

    class Connection:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, values):
            self.queries.append((sql, values))

    conn = Connection()
    observer = WorkflowObservability(None, PostgresModelUsage(lambda: conn))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: SimpleNamespace(
        text='{"ok":true}',
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=30, thoughts_token_count=20),
    )))
    gateway = ModelGateway(ScriptedLLM([]), GeminiClient("gemini-test", client=client), sink=observer)
    with observer.subscriber("test-run", "subtok_" + "ab12" * 6, "standard"):
        gateway.client("income").complete("system", "synthetic input")
    measurements = [values for sql, values in conn.queries if "INSERT INTO model_usage\n" in sql]
    receipts = [UsageEvent.model_validate_json(values[1]) for sql, values in conn.queries
                if "INSERT INTO model_usage_outbox" in sql]
    assert [row[6] for row in measurements] == ["local", "external"]
    assert [(r.item, r.quantity) for r in receipts] == [
        ("external-llm:input", 100), ("external-llm:output", 50),
    ]


def test_cpu_meter_failure_does_not_invent_cost(caplog):
    def broken_meter():
        raise RuntimeError("unavailable")

    sink = MemorySink()
    gateway = ModelGateway(ScriptedLLM(['{"answer":"ok"}']), sink=sink, cpu_meter=broken_meter)
    gateway.client("recommendation").complete("system", "test")
    assert "cpu_seconds" not in sink.events[0]
    assert "CPU measurement unavailable" in caplog.text


def test_missing_provider_token_counts_are_not_recorded_as_zero():
    class Model(ScriptedLLM):
        def __init__(self):
            super().__init__(['{"answer":"ok"}'])
            self.stats = []

        def complete(self, *args, **kwargs):
            response = super().complete(*args, **kwargs)
            self.stats.append({"input_tokens_reported": False, "output_tokens_reported": False})
            return response

    sink = MemorySink()
    gateway = ModelGateway(Model(), sink=sink)
    gateway.client("recommendation").complete("system", "test")
    assert sink.events[0]["input_tokens"] is None
    assert sink.events[0]["output_tokens"] is None


@pytest.mark.asyncio
async def test_offloaded_worker_keeps_run_outside_event_loop_thread():
    loop_thread = threading.get_ident()
    store = InMemoryOrchestratorStore()
    threads = []
    service = OrchestratorService(
        store, ["SYNTHETIC"],
        lambda subscriber_id, run_date, run_id: threads.append(threading.get_ident()) or {"outcome": "SENT"},
    )
    worker = make_orchestrator_worker(None, service, publisher=object(), offload_run=True)
    await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="thread-test"))
    assert len(threads) == 1
    assert threads[0] != loop_thread


@pytest.mark.asyncio
async def test_offloaded_worker_waits_for_model_work_when_cancelled():
    from types import SimpleNamespace

    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()

    class Service:
        def start_run(self, run_date, **kwargs):
            return SimpleNamespace(run_id=kwargs["run_id"])

        def run(self, run_id):
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=5)
            finished.set()
            return SimpleNamespace(status=RunStatus.COMPLETED)

    worker = make_orchestrator_worker(None, Service(), publisher=object(), offload_run=True)
    task = asyncio.create_task(worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="cancel-test")))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


@pytest.fixture
def gateway():
    _, _, message = next(case for case in GOLDEN if case[1]["trigger_code"] == "LOW_SCORE")
    model = ScriptedLLM([message, '{"verdict":"pass","reasons":[]}'])
    sink = MemorySink()
    server = make_server(ModelGateway(model, sink=sink), port=0, api_key="test-key")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield GatewayHTTPClient(f"http://127.0.0.1:{server.server_port}", "test-key"), sink
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def synthetic_deps(writer):
    return runner.RunnerDeps(
        subscribers=runner.FakeSubscriberSource([]),
        lookup=runner.FakeLookup({"SYNTHETIC": "111"}),
        report_service=runner.FakeReportService({
            "111": {"bureau": "FIRST_CENTRAL", "score": 572, "non_performing_count": 0}
        }),
        snapshots=runner.InMemorySnapshotStore(),
        repayments=runner.StubRepaymentSource({}),
        recommendations=runner.InMemoryRecommendationStore(),
        decision_log=runner.InMemoryDecisionLog(),
        llm=runner.FakeLLM(),
        recommendation_writer=writer,
    )


@pytest.mark.asyncio
async def test_nats_handler_runs_recommendation_and_reviewer_through_gateway(gateway):
    client, sink = gateway
    deps = synthetic_deps(GatewayRecommendationWriter.from_gateway(client))
    store = InMemoryOrchestratorStore()

    def process(subscriber_id, run_date, run_id):
        return runner.process_and_log_subscriber(
            subscriber_id, run_date, run_id, deps,
            runner.RunnerConfig(dry_run=True), runner.RunState(),
            datetime(2026, 11, 20, 9, tzinfo=timezone.utc),
        ).model_dump(mode="json")

    service = OrchestratorService(store, ["SYNTHETIC"], process)
    worker = make_orchestrator_worker(None, service, publisher=object())
    await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="synthetic-run"))

    assert store.get_run("synthetic-run").status == RunStatus.COMPLETED
    row = store.list_subscriber_runs("synthetic-run")[0]
    assert row.status == SubscriberRunStatus.COMPLETED
    assert row.result["triggers_sent"] == ["LOW_SCORE"]
    assert "REVIEW:LOW_SCORE:pass" in row.result["notes"]
    assert row.result["input_tokens"] == 200
    assert row.result["output_tokens"] == 120
    assert [event["agent"] for event in sink.events] == ["recommendation", "reviewer"]
    assert deps.recommendations.records == []


def test_gateway_path_requires_dry_run_and_disables_auto_publish(gateway):
    client, sink = gateway
    deps = synthetic_deps(GatewayRecommendationWriter.from_gateway(client))
    for cfg in (runner.RunnerConfig(dry_run=False), runner.RunnerConfig(dry_run=True, auto_publish=True)):
        with pytest.raises(ValueError, match="GATEWAY_RECOMMENDATION_REQUIRES_DRY_RUN"):
            runner.process_one_subscriber(
                "SYNTHETIC", date(2026, 11, 20), "test", deps, cfg,
                runner.RunState(), datetime.now(timezone.utc),
            )
    assert not sink.events


def test_opt_in_gateway_saves_shadow_draft_without_publishing(gateway):
    client, sink = gateway
    deps = synthetic_deps(GatewayRecommendationWriter.from_gateway(client))
    saved = []
    deps.draft_store = lambda record, day, reviewed: saved.append((record, day, reviewed))
    row = runner.process_and_log_subscriber(
        "SYNTHETIC", date(2026, 11, 20), "test-run", deps,
        runner.RunnerConfig(dry_run=True, save_gateway_drafts=True),
        runner.RunState(), datetime(2026, 11, 20, 9, tzinfo=timezone.utc),
    )
    assert row.outcome == runner.Outcome.DRAFTED
    assert row.triggers_sent == []
    assert row.triggers_drafted == ["LOW_SCORE"]
    assert saved[0][1] == date(2026, 11, 20)
    assert saved[0][2].mode == "shadow"
    assert saved[0][2].review.verdict.value == "pass"
    assert deps.recommendations.records == []
    assert len(sink.events) == 2


def test_draft_store_failure_is_not_reported_as_success(gateway):
    client, _ = gateway
    deps = synthetic_deps(GatewayRecommendationWriter.from_gateway(client))

    def broken(record, day, reviewed):
        raise runner.DraftStorageUnavailable("store unavailable")

    deps.draft_store = broken
    row = runner.process_and_log_subscriber(
        "SYNTHETIC", date(2026, 11, 20), "test-run", deps,
        runner.RunnerConfig(dry_run=True, save_gateway_drafts=True),
        runner.RunState(), datetime.now(timezone.utc),
    )
    assert row.outcome == runner.Outcome.ERROR
    assert row.reasons == ["UNEXPECTED_ERROR:DraftStorageUnavailable"]
    assert row.retryable is True
    assert deps.recommendations.records == []


def test_gateway_failures_are_reported_not_successful_fallbacks():
    client = GatewayHTTPClient("http://127.0.0.1:1", "test-key", timeout=1)
    deps = synthetic_deps(GatewayRecommendationWriter.from_gateway(client))
    row = runner.process_and_log_subscriber(
        "SYNTHETIC", date(2026, 11, 20), "test", deps,
        runner.RunnerConfig(dry_run=True), runner.RunState(), datetime.now(timezone.utc),
    )
    assert row.outcome == runner.Outcome.ERROR
    assert row.reasons == ["UNEXPECTED_ERROR:RuntimeError"]
    assert deps.recommendations.records == []


def test_reviewer_unavailable_is_reported_in_shadow_mode():
    _, facts, message = next(case for case in GOLDEN if case[1]["trigger_code"] == "LOW_SCORE")
    writer = GatewayRecommendationWriter(ScriptedLLM([message]), ScriptedLLM([]))
    result = writer.write(
        TriggerFacts(trigger_code=TriggerCode.LOW_SCORE, facts={
            "current_score": facts["current_score"], "score_line": facts["score_line"],
        }),
        facts["bureau"],
    )
    assert result.review.verdict.value == "unavailable"
    assert result.mode == "shadow"


@pytest.fixture
def worker_test_env(monkeypatch):
    settings = {
        "ORCHESTRATOR_MODEL_BACKEND": "local-gateway",
        "ORCHESTRATOR_SYNTHETIC_DATA": "1",
        "ORCHESTRATOR_USE_VAULT": "0",
        "ORCHESTRATOR_TEST_SUBSCRIBER_IDS": "SYNTHETIC",
        "ORCHESTRATOR_TEST_NATS_URL": "nats://localhost:5222",
        "ORCHESTRATOR_TEST_DATABASE_URL": "test-db",
        "ORCHESTRATOR_TEST_SNAPSHOTS_COLLECTION": "test_snapshots",
        "ORCHESTRATOR_TEST_DECISION_COLLECTION": "test_decisions",
        "LLAMA_API_KEY": "test-key",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    return settings


def test_worker_legacy_backend_is_default(monkeypatch):
    monkeypatch.delenv("ORCHESTRATOR_MODEL_BACKEND", raising=False)
    assert run_worker._gateway_test_subscribers(False, True) is None


@pytest.mark.asyncio
async def test_worker_rejects_draft_storage_outside_existing_data_mode(worker_test_env, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_SAVE_DRAFTS", "1")
    with pytest.raises(ValueError, match="requires existing-data"):
        await run_worker.serve()


def test_mongo_selection_only_fetches_requested_subscribers():
    class Collection:
        def find(self, query, projection):
            assert query == {"subscriber_id": {"$in": ["A", "B"]}}
            assert "bvn" not in projection
            return [{"subscriber_id": "A"}]

    assert make_mongo_source(Collection(), only={"B", "A"}).find_candidates() == [{"subscriber_id": "A"}]


@pytest.mark.parametrize("dry_run,publish", [(False, False), (True, True)])
def test_worker_gateway_rejects_non_dry_run_or_publishing(worker_test_env, dry_run, publish):
    with pytest.raises(ValueError, match="requires ORCHESTRATOR_DRY_RUN"):
        run_worker._gateway_test_subscribers(dry_run, publish)


@pytest.mark.parametrize("missing", [
    "ORCHESTRATOR_SYNTHETIC_DATA", "ORCHESTRATOR_TEST_SUBSCRIBER_IDS", "LLAMA_API_KEY",
    "ORCHESTRATOR_TEST_NATS_URL", "ORCHESTRATOR_TEST_DATABASE_URL",
    "ORCHESTRATOR_TEST_SNAPSHOTS_COLLECTION", "ORCHESTRATOR_TEST_DECISION_COLLECTION",
])
def test_worker_gateway_requires_synthetic_attestation_and_test_settings(worker_test_env, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises((ValueError, RuntimeError)):
        run_worker._gateway_test_subscribers(True, False)


def test_worker_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_MODEL_BACKEND", "typo")
    with pytest.raises(ValueError, match="ORCHESTRATOR_MODEL_BACKEND"):
        run_worker._gateway_test_subscribers(True, False)


def test_worker_gateway_rejects_vault_access(worker_test_env, monkeypatch):
    monkeypatch.setenv("ORCHESTRATOR_USE_VAULT", "1")
    with pytest.raises(ValueError, match="does not support vault"):
        run_worker._gateway_test_subscribers(True, False)


@pytest.mark.parametrize("setting", ["ORCHESTRATOR_UNPROTECTED_DATA_TEST", "ORCHESTRATOR_USE_VAULT"])
def test_existing_gateway_requires_explicit_opt_in_and_vault(worker_test_env, monkeypatch, setting):
    monkeypatch.setenv("ORCHESTRATOR_MODEL_BACKEND", "local-gateway-existing")
    monkeypatch.setenv("ORCHESTRATOR_UNPROTECTED_DATA_TEST", "1")
    monkeypatch.setenv("ORCHESTRATOR_USE_VAULT", "1")
    monkeypatch.delenv(setting)
    with pytest.raises(ValueError):
        run_worker._gateway_test_subscribers(True, False)


def test_existing_token_check_rejects_missing_erased_and_duplicate_tokens(monkeypatch):
    import vault.mongo_store

    token = "subtok_" + "a" * 24
    names = runner.CollectionNames(report_source="reports")

    class Cursor(list):
        def limit(self, count):
            return self[:count]

    class Subscribers:
        rows = {}

        def find(self, query, projection):
            return Cursor(self.rows.get(query["subscriber_id"], []))

    source = Subscribers()

    class VaultStore:
        active = True

        def __init__(self, collection):
            pass

        def get_token(self, value):
            if not self.active:
                return None
            return type("Token", (), {"erased_at": None})()

    monkeypatch.setattr(vault.mongo_store, "MongoVaultStore", VaultStore)
    db = {names.subscribers: source, names.vault_tokens: object()}
    source.rows = {"A": [{"pii_token": token}]}
    assert run_worker._existing_subscriber_tokens(db, names, {"A"}) == {"A": token}
    source.rows["A"] = [{"pii_token": "not-a-token"}]
    with pytest.raises(ValueError, match="valid vault token"):
        run_worker._existing_subscriber_tokens(db, names, {"A"})
    source.rows["A"] = [{"pii_token": token}, {"pii_token": token}]
    with pytest.raises(ValueError, match="valid vault token"):
        run_worker._existing_subscriber_tokens(db, names, {"A"})
    source.rows = {"A": [{"pii_token": token}], "B": [{"pii_token": token}]}
    with pytest.raises(ValueError, match="distinct vault tokens"):
        run_worker._existing_subscriber_tokens(db, names, {"A", "B"})
    VaultStore.active = False
    with pytest.raises(ValueError, match="active vault record"):
        run_worker._existing_subscriber_tokens(db, names, {"A"})


def test_postgres_decision_log_uses_token_not_subscriber_id():
    from .decision_log import PostgresDecisionLog

    calls = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params):
            calls.append((query, params))

    row = runner.DecisionRow(
        run_id="run-a", subscriber_id="private-id", run_date="2026-11-20",
        outcome=runner.Outcome.SKIPPED, reasons=["BVN_NOT_FOUND"],
    )
    log = PostgresDecisionLog(Connection, {"private-id": "subtok_" + "a" * 24})
    log.write(row)
    assert calls[0][1][1] == "subtok_" + "a" * 24
    assert "private-id" not in repr(calls)
    assert "subscriber_id" not in json.loads(calls[0][1][2])
    with pytest.raises(ValueError, match="TOKEN_UNAVAILABLE"):
        PostgresDecisionLog(Connection, {}).write(row)
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("test_var,regular_var", [
    ("ORCHESTRATOR_TEST_NATS_URL", "NATS_URL"),
    ("ORCHESTRATOR_TEST_DATABASE_URL", "ORCHESTRATOR_DATABASE_URL"),
])
async def test_worker_rejects_shared_test_services(worker_test_env, monkeypatch, test_var, regular_var):
    monkeypatch.setenv(regular_var, worker_test_env[test_var])
    with pytest.raises(ValueError, match="require separate"):
        await run_worker.serve()


def test_worker_gateway_rejects_unavailable_local_model(worker_test_env, monkeypatch):
    import local_inference.client

    class UnavailableModel:
        def __init__(self, *args, **kwargs):
            pass

        def check_ready(self):
            raise ConnectionError("unavailable")

    monkeypatch.setattr(local_inference.client, "LocalLLMClient", UnavailableModel)
    with pytest.raises(RuntimeError, match="unavailable or rejected"):
        run_worker._local_gateway_writer()


def test_synthetic_gateway_enables_gemini_only_when_opted_in(worker_test_env, monkeypatch):
    import agents.recommendation.agent
    import local_inference.client

    class ReadyModel(ScriptedLLM):
        def check_ready(self):
            pass

    local = ReadyModel(['{"ok":true}', RuntimeError("local unavailable")])
    external = ScriptedLLM(['{"ok":true}'])
    external.model_version = "gemini-test"
    monkeypatch.setattr(local_inference.client, "LocalLLMClient", lambda *args, **kwargs: local)
    monkeypatch.setattr(agents.recommendation.agent, "GeminiClient", lambda **kwargs: external)
    monkeypatch.setenv("ORCHESTRATOR_SYNTHETIC_GEMINI", "1")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    sink = MemorySink()
    gateway = run_worker._local_gateway_runtime(sink, allow_synthetic_gemini=True)
    gateway.client("recommendation").complete("system", "synthetic input")
    gateway.client("recommendation").complete("system", "synthetic input")
    assert [event["route"] for event in sink.events] == ["local", "local", "external"]
    assert len(external.calls) == 1

    monkeypatch.delenv("ORCHESTRATOR_SYNTHETIC_GEMINI")
    gateway = run_worker._local_gateway_runtime(allow_synthetic_gemini=True)
    assert gateway._external_src is None


def test_gemini_opt_in_requires_configuration_and_is_blocked_for_existing_data(worker_test_env, monkeypatch):
    import local_inference.client
    import model_gateway.cpu_meter

    class ReadyModel(ScriptedLLM):
        def check_ready(self):
            pass

    monkeypatch.setattr(local_inference.client, "LocalLLMClient", lambda *args, **kwargs: ReadyModel([]))
    monkeypatch.setenv("ORCHESTRATOR_SYNTHETIC_GEMINI", "1")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_MODEL"):
        run_worker._local_gateway_runtime(allow_synthetic_gemini=True)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        run_worker._local_gateway_runtime(allow_synthetic_gemini=True)

    monkeypatch.setenv("ORCHESTRATOR_MODEL_BACKEND", "local-gateway-existing")
    monkeypatch.setenv("ORCHESTRATOR_LLAMA_PID", "123")
    monkeypatch.setattr(model_gateway.cpu_meter, "ProcessCpuMeter", lambda pid: type(
        "Meter", (), {"read": lambda self: 0.0}
    )())
    gateway = run_worker._local_gateway_runtime(allow_synthetic_gemini=True)
    assert gateway._external_src is None


def test_existing_gateway_prints_draft_only_with_explicit_opt_in(worker_test_env, monkeypatch, capsys):
    import local_inference.client
    import model_gateway.cpu_meter

    _, facts, message = next(case for case in GOLDEN if case[1]["trigger_code"] == "LOW_SCORE")

    class ReadyModel(ScriptedLLM):
        def check_ready(self):
            pass

    monkeypatch.setenv("ORCHESTRATOR_MODEL_BACKEND", "local-gateway-existing")
    monkeypatch.setenv("ORCHESTRATOR_LLAMA_PID", "123")
    monkeypatch.setattr(model_gateway.cpu_meter, "ProcessCpuMeter", lambda pid: type(
        "Meter", (), {"read": lambda self: 0.0}
    )())
    monkeypatch.setenv("ORCHESTRATOR_SHOW_SYNTHETIC_DRAFT", "1")
    monkeypatch.delenv("ORCHESTRATOR_SHOW_EXISTING_DRAFT", raising=False)
    monkeypatch.setattr(
        local_inference.client, "LocalLLMClient",
        lambda *args, **kwargs: ReadyModel([message, '{"verdict":"pass","reasons":[]}']),
    )
    writer = run_worker._local_gateway_writer()
    result = writer.write(
        TriggerFacts(trigger_code=TriggerCode.LOW_SCORE, facts={
            "current_score": facts["current_score"], "score_line": facts["score_line"],
        }),
        facts["bureau"],
    )
    assert result.review.verdict.value == "pass"
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("ORCHESTRATOR_SHOW_EXISTING_DRAFT", "1")
    run_worker._local_gateway_writer().write(
        TriggerFacts(trigger_code=TriggerCode.LOW_SCORE, facts={
            "current_score": facts["current_score"], "score_line": facts["score_line"],
        }),
        facts["bureau"],
    )
    assert json.loads(capsys.readouterr().out)["review_verdict"] == "pass"


@pytest.mark.asyncio
async def test_worker_local_gateway_runs_selected_synthetic_subscriber(worker_test_env, monkeypatch, capsys):
    import local_inference.client

    _, _, message = next(case for case in GOLDEN if case[1]["trigger_code"] == "LOW_SCORE")
    class ReadyModel(ScriptedLLM):
        def check_ready(self):
            pass

    model = ReadyModel([message, '{"verdict":"pass","reasons":[]}'])
    def make_local(*args, **kwargs):
        assert kwargs["direct"] is True
        return model

    monkeypatch.setattr(local_inference.client, "LocalLLMClient", make_local)
    monkeypatch.setenv("GEMINI_MODEL", "must-not-be-used")
    monkeypatch.setenv("ORCHESTRATOR_SHOW_SYNTHETIC_DRAFT", "1")
    ids = run_worker._gateway_test_subscribers(True, False)
    assert ids is not None
    writer = run_worker._local_gateway_writer()
    gateway = writer.writer._llm._gw
    assert gateway._external_src is None
    deps = synthetic_deps(writer)
    deps.subscribers = runner._OnlySource(runner.FakeSubscriberSource([
        {"subscriber_id": "SYNTHETIC", "plan": "PRO", "subscription_status": "active", "cycle_day": 20},
        {"subscriber_id": "OTHER", "plan": "PRO", "subscription_status": "active", "cycle_day": 20},
    ]), ids)
    store = InMemoryOrchestratorStore()

    def process(subscriber_id, run_date, run_id):
        return runner.process_and_log_subscriber(
            subscriber_id, run_date, run_id, deps, runner.RunnerConfig(dry_run=True),
            runner.RunState(), datetime(2026, 11, 20, 9, tzinfo=timezone.utc),
        ).model_dump(mode="json")

    service = OrchestratorService(
        store, lambda day: select_subscribers(day, deps.subscribers).due, process
    )
    worker = make_orchestrator_worker(None, service, publisher=object())
    await worker._handler(daily_run_to_bus_event(date(2026, 11, 20), run_id="gateway-test"))
    rows = store.list_subscriber_runs("gateway-test")
    assert len(rows) == 1
    assert rows[0].subscriber_id == "SYNTHETIC"
    assert rows[0].result["triggers_sent"] == ["LOW_SCORE"]
    assert "REVIEW:LOW_SCORE:pass" in rows[0].result["notes"]
    assert [event["route"] for event in gateway._sink.events] == ["local", "local"]
    assert not deps.recommendations.records
    preview = json.loads(capsys.readouterr().out)
    assert preview["draft"]["title"]
    assert preview["review_verdict"] == "pass"


def test_direct_local_model_disables_proxy_and_redirects(monkeypatch):
    from local_inference.client import LocalLLMClient

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/v1/models")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Redirect)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("no_proxy", "")
        client = LocalLLMClient(f"http://127.0.0.1:{server.server_port}", direct=True)
        with pytest.raises(RuntimeError, match="HTTP 302"):
            client.check_ready()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.asyncio
async def test_worker_wires_isolated_gateway_mode(worker_test_env, monkeypatch):
    import orchestrator.service

    monkeypatch.setenv("MONGO_URI", "mongodb://localhost:27017")
    monkeypatch.setenv("MONGO_DB", "synthetic")
    monkeypatch.setenv("NATS_URL", "nats://localhost:4222")
    monkeypatch.setenv("ORCHESTRATOR_DATABASE_URL", "regular-db")
    monkeypatch.setenv("GEMINI_MODEL", "must-not-be-used")
    monkeypatch.delenv("ORCHESTRATOR_DRY_RUN", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_AUTO_PUBLISH", raising=False)
    monkeypatch.setattr(runner.CollectionNames, "from_env", lambda: runner.CollectionNames(report_source="reports"))
    writer = object()
    monkeypatch.setattr(run_worker, "_local_gateway_writer", lambda sink=None: writer)
    monkeypatch.setattr(runner, "GeminiClient", lambda **kwargs: pytest.fail("Gemini must not be constructed"))
    captured = {}
    deps = synthetic_deps(None)

    class FakeMongo:
        def __init__(self, *args, **kwargs):
            pass

        def __getitem__(self, name):
            return object()

        def close(self):
            pass

    def build_deps(main, report, rebound, names, llm, *, only, use_vault):
        captured.update(names=names, only=only)
        return deps

    class Connection:
        def jetstream(self):
            return object()

        async def drain(self):
            pass

    class Worker:
        async def start(self):
            pass

        async def run_forever(self, stop):
            pass

        async def stop(self):
            pass

    async def connect(*, servers):
        captured["nats_url"] = servers
        return Connection()

    async def ensure(js):
        pass

    def make_worker(js, service, **kwargs):
        captured.update(kwargs)
        return Worker()

    def make_service(store, due, process, *, run_lock):
        return object()

    monkeypatch.setattr(run_worker, "MongoClient", FakeMongo)
    monkeypatch.setattr(run_worker.nats, "connect", connect)
    monkeypatch.setattr(run_worker, "ensure_streams", ensure)
    monkeypatch.setattr(run_worker, "make_orchestrator_worker", make_worker)
    monkeypatch.setattr(runner, "build_mongo_deps", build_deps)
    monkeypatch.setattr(orchestrator.service, "OrchestratorService", make_service)
    await run_worker.serve()
    assert deps.recommendation_writer is writer
    assert captured["only"] == {"SYNTHETIC"}
    assert captured["names"].snapshots == "test_snapshots"
    assert captured["names"].decision_log == "test_decisions"
    assert captured["nats_url"] == worker_test_env["ORCHESTRATOR_TEST_NATS_URL"]
    assert captured["subject"] == run_worker.ORCHESTRATOR_TEST_SUBJECT
    assert captured["durable"] == run_worker.ORCHESTRATOR_TEST_DURABLE


@pytest.mark.asyncio
@pytest.mark.parametrize("save_drafts", [False, True])
async def test_existing_worker_uses_vault_tokens_in_postgres_and_processes_selected_data(worker_test_env, monkeypatch, save_drafts):
    import orchestrator.service
    import psycopg

    token = "subtok_" + "a" * 24
    for key, value in {
        "ORCHESTRATOR_MODEL_BACKEND": "local-gateway-existing",
        "ORCHESTRATOR_UNPROTECTED_DATA_TEST": "1",
        "ORCHESTRATOR_USE_VAULT": "1",
        "MONGO_URI": "mongodb://existing",
        "MONGO_DB": "existing",
        "NATS_URL": "nats://existing",
        "ORCHESTRATOR_DATABASE_URL": "existing-db",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("ORCHESTRATOR_DRY_RUN", raising=False)
    monkeypatch.delenv("ORCHESTRATOR_AUTO_PUBLISH", raising=False)
    monkeypatch.setenv("ORCHESTRATOR_SAVE_DRAFTS", "1" if save_drafts else "0")
    monkeypatch.setattr(runner.CollectionNames, "from_env", lambda: runner.CollectionNames(report_source="reports"))
    monkeypatch.setattr(run_worker, "_existing_subscriber_tokens", lambda db, names, ids: {"SYNTHETIC": token})

    _, _, message = next(case for case in GOLDEN if case[1]["trigger_code"] == "LOW_SCORE")
    def make_writer(sink=None):
        samples = iter([1.0, 1.5, 2.0, 2.75])
        gateway = ModelGateway(
            ScriptedLLM([message, '{"verdict":"pass","reasons":[]}']),
            sink=sink, cpu_meter=lambda: next(samples),
        )
        return GatewayRecommendationWriter(gateway.client("recommendation"), gateway.client("reviewer"))
    monkeypatch.setattr(run_worker, "_local_gateway_writer", make_writer)
    from audit_logs.audit_log import AuditLog, AuditQuery, InMemoryAuditStore
    audit = AuditLog(InMemoryAuditStore())
    monkeypatch.setattr(runner, "build_audit_log", lambda: audit)
    deps = synthetic_deps(None)
    deps.subscribers = runner.FakeSubscriberSource([
        {"subscriber_id": "SYNTHETIC", "plan": "PRO", "subscription_status": "active", "cycle_day": 20}
    ])
    captured = {"sql": []}

    class FakeMongo:
        def __init__(self, *args, **kwargs):
            pass

        def __getitem__(self, name):
            return object()

        def close(self):
            pass

    class Database:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query, params=()):
            captured["sql"].append((query, params))
            self.query, self.params = query, params
            return self

        def fetchone(self):
            if "recommendation_draft_events" in self.query:
                return ("recommendation_drafts", "recommendation_draft_events")
            if "RETURNING draft_id" in self.query:
                return (self.params[0],)
            return ("orchestrator_decision_log",)

    def build_deps(main, report, rebound, names, llm, *, only, use_vault):
        assert only == {"SYNTHETIC"}
        assert use_vault is True
        captured["snapshots"] = names.snapshots
        return deps

    class Service:
        def __init__(self, store, due, process, *, run_lock):
            self.due = due
            self.process = process

    class JetStream:
        async def stream_info(self, name):
            assert name == "CCQ_EVENTS"

    class Connection:
        def jetstream(self):
            return JetStream()

        async def drain(self):
            pass

    class Worker:
        def __init__(self, service):
            self.service = service

        async def start(self):
            pass

        async def run_forever(self, stop):
            day = date(2026, 11, 20)
            assert self.service.due(day) == [token]
            captured["result"] = self.service.process(token, day, "gateway-run")

        async def stop(self):
            pass

    async def connect(*, servers):
        assert servers == "nats://existing"
        return Connection()

    def make_worker(js, service, **kwargs):
        assert kwargs["subject"] == run_worker.ORCHESTRATOR_EXISTING_SUBJECT
        assert kwargs["durable"] == run_worker.ORCHESTRATOR_EXISTING_DURABLE
        kwargs["on_run_finished"]("gateway-run", "COMPLETED")
        return Worker(service)

    monkeypatch.setattr(run_worker, "MongoClient", FakeMongo)
    monkeypatch.setattr(run_worker.nats, "connect", connect)
    monkeypatch.setattr(run_worker, "ensure_streams", lambda *_: pytest.fail("must not modify streams"))
    monkeypatch.setattr(run_worker, "make_orchestrator_worker", make_worker)
    monkeypatch.setattr(runner, "build_mongo_deps", build_deps)
    monkeypatch.setattr(orchestrator.service, "OrchestratorService", Service)
    monkeypatch.setattr(psycopg, "connect", lambda dsn: Database())
    await run_worker.serve()
    assert captured["snapshots"] == "runner_bureau_snapshots"
    assert captured["result"]["subscriber_id"] == token
    if save_drafts:
        assert captured["result"]["outcome"] == "DRAFTED"
        assert captured["result"]["triggers_drafted"] == ["LOW_SCORE"]
        assert captured["result"]["triggers_sent"] == []
        drafts = [params for query, params in captured["sql"] if "INSERT INTO recommendation_drafts" in query]
        assert len(drafts) == 1 and drafts[0][3] == token
        assert json.loads(drafts[0][5])["review"]["verdict"] == "pass"
    else:
        assert captured["result"]["triggers_sent"] == ["LOW_SCORE"]
    assert "REVIEW:LOW_SCORE:pass" in captured["result"]["notes"]
    assert token in repr(captured["sql"])
    assert "SYNTHETIC" not in repr(captured["sql"])
    model_rows = [params for query, params in captured["sql"] if "INSERT INTO model_usage\n" in query]
    assert [row[4] for row in model_rows] == ["recommendation", "reviewer"]
    assert all(row[2:4] == ("gateway-run", token) for row in model_rows)
    receipts = [json.loads(params[1]) for query, params in captured["sql"] if "INSERT INTO model_usage_outbox" in query]
    assert [receipt["quantity"] for receipt in receipts] == [0.5, 0.75]
    assert all(receipt["plan"] == "PRO" and receipt["run_id"] == "gateway-run" for receipt in receipts)
    assert len(audit.query(AuditQuery(run_id="gateway-run"))) == 3
    assert not deps.recommendations.records


@pytest.mark.asyncio
async def test_gateway_test_publisher_uses_only_test_subject(monkeypatch):
    from . import publish_gateway_test

    sent = []

    class Connection:
        def jetstream(self):
            return object()

        async def drain(self):
            pass

    class Publisher:
        def __init__(self, js):
            pass

        async def publish_to(self, subject, event):
            sent.append((subject, event))

    async def connect(*, servers):
        assert servers == "nats://test"
        return Connection()

    async def ensure(js):
        pass

    monkeypatch.setattr(publish_gateway_test.nats, "connect", connect)
    monkeypatch.setattr(publish_gateway_test, "ensure_streams", ensure)
    monkeypatch.setattr(publish_gateway_test, "EventPublisher", Publisher)
    run_id = await publish_gateway_test.publish(date(2026, 11, 20), "nats://test")
    assert len(sent) == 1
    assert sent[0][0] == run_worker.ORCHESTRATOR_TEST_SUBJECT
    assert sent[0][1].payload["run_id"] == run_id
    assert sent[0][1].payload["run_date"] == "2026-11-20"


@pytest.mark.asyncio
async def test_existing_gateway_publisher_uses_existing_stream_without_modifying_it(monkeypatch):
    from . import publish_gateway_test

    seen = []

    class JetStream:
        async def stream_info(self, name):
            seen.append(name)

    class Connection:
        def jetstream(self):
            return JetStream()

        async def drain(self):
            pass

    class Publisher:
        def __init__(self, js):
            pass

        async def publish_to(self, subject, event):
            seen.append(subject)

    async def connect(*, servers):
        return Connection()

    monkeypatch.setattr(publish_gateway_test.nats, "connect", connect)
    monkeypatch.setattr(publish_gateway_test, "ensure_streams", lambda *_: pytest.fail("must not update streams"))
    monkeypatch.setattr(publish_gateway_test, "EventPublisher", Publisher)
    await publish_gateway_test.publish(date(2026, 11, 20), "nats://existing", existing=True)
    assert seen == ["CCQ_EVENTS", run_worker.ORCHESTRATOR_EXISTING_SUBJECT]
