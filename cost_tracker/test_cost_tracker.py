import asyncio
import logging
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest
from event_bus import BusEvent, EventPublisher, Reject

from cost_tracker.counters import add_to_counters, day_key, event_key, quota_key
from cost_tracker.bad_receipts import redact_identifiers
from cost_tracker import consumer
from cost_tracker import event_consumer
from cost_tracker import run_worker
from cost_tracker.enforce import load_budgets
from cost_tracker.event_consumer import (
    USAGE_EVENT_TYPE,
    publish_usage_receipt,
    usage_receipt_from_bus_event,
    usage_to_bus_event,
)
from cost_tracker.pricing import load_prices
from cost_tracker.usage_event import UsageEvent

OCCURRED_AT = datetime(2026, 11, 15, 8, 0, tzinfo=timezone.utc)
SUBSCRIBER_TOKEN = "subtok_" + "ab12" * 6


def receipt(**changes):
    value = {
        "event_id": "usage-1",
        "occurred_at": OCCURRED_AT,
        "source": "model_gateway",
        "tier": "external",
        "item": "external-llm:input",
        "quantity": 1200,
        "unit": "tokens",
        "plan": "standard",
        "subscriber_ref": SUBSCRIBER_TOKEN,
        "agent": "concierge",
    }
    return {**value, **changes}


def test_default_config_files_load_from_package_directory():
    assert "external-llm:input" in load_prices()
    assert "company" in load_budgets()


@pytest.mark.asyncio
async def test_cost_tracker_cancellation_stops_worker_before_draining(monkeypatch):
    calls = []
    running = asyncio.Event()

    class Redis:
        def close(self):
            calls.append("redis closed")

    class Worker:
        async def start(self):
            pass

        async def run_forever(self, stop):
            running.set()
            await asyncio.Event().wait()

        async def stop(self):
            calls.append("worker stopped")

    class Connection:
        def jetstream(self):
            return self

        async def stream_info(self, name):
            pass

        async def drain(self):
            calls.append("nats drained")

    async def connect(**kwargs):
        return Connection()

    monkeypatch.setenv("NATS_URL", "nats://test")
    monkeypatch.setenv("USD_TO_NGN", "1500")
    monkeypatch.setenv("COST_TRACKER_EXISTING_STREAMS", "1")
    monkeypatch.setattr(run_worker.nats, "connect", connect)
    monkeypatch.setattr(run_worker, "get_redis", Redis)
    monkeypatch.setattr(run_worker, "make_usage_worker", lambda *args, **kwargs: Worker())
    task = asyncio.create_task(run_worker.serve())
    await running.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == ["worker stopped", "nats drained", "redis closed"]


def test_cost_tracker_ctrl_c_stops_without_traceback():
    script = """
import asyncio
import os
import signal
from cost_tracker import run_worker

os.environ.update(NATS_URL="nats://test", USD_TO_NGN="1500", COST_TRACKER_EXISTING_STREAMS="1")

class Redis:
    def close(self):
        print("redis closed")

class Worker:
    async def start(self):
        pass
    async def run_forever(self, stop):
        signal.raise_signal(signal.SIGINT)
        await asyncio.Event().wait()
    async def stop(self):
        print("worker stopped")

class Connection:
    def jetstream(self):
        return self
    async def stream_info(self, name):
        pass
    async def drain(self):
        print("nats drained")

async def connect(**kwargs):
    return Connection()

run_worker.nats.connect = connect
run_worker.get_redis = Redis
run_worker.make_usage_worker = lambda *args, **kwargs: Worker()
run_worker.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=os.getcwd(),
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["worker stopped", "nats drained", "redis closed"]
    assert "Cost Tracker stopped" in result.stderr
    assert "Traceback" not in result.stderr


def test_granite_cpu_receipt_is_priced_and_attributed_to_run(monkeypatch):
    raw = receipt(
        tier="local", item="granite-4.2-3b-Q4_K_M", quantity=2.5,
        unit="cpu_seconds", run_id="gateway-run", agent="reviewer",
    )
    saved = []
    monkeypatch.setattr(consumer, "write_ledger_row", lambda connection, row: saved.append(row) or True)
    monkeypatch.setattr(consumer, "add_to_counters", lambda client, row: None)
    result = consumer.handle_receipt(raw, load_prices(), {}, object(), object(), 1)
    assert result["cost_ngn"] == Decimal("1.2500")
    assert saved[0]["run_id"] == "gateway-run"
    assert saved[0]["plan"] == "standard"
    assert saved[0]["agent"] == "reviewer"
    assert usage_receipt_from_bus_event(usage_to_bus_event(raw))["run_id"] == "gateway-run"


@pytest.mark.asyncio
async def test_outbox_retries_unacknowledged_receipt_with_same_id():
    from cost_tracker.model_usage import deliver_outbox

    raw = UsageEvent.model_validate(receipt(
        tier="local", item="granite-4.2-3b-Q4_K_M",
        quantity=2.5, unit="cpu_seconds", run_id="gateway-run",
    )).model_dump(mode="json")

    class Store:
        def __init__(self):
            self.delivered = []

        def pending(self):
            return [("usage-1", raw)]

        def mark_delivered(self, event_id):
            self.delivered.append(event_id)

    class JetStream:
        def __init__(self, fail, stop):
            self.fail, self.stop = fail, stop
            self.ids = []

        async def publish(self, subject, data, headers=None, timeout=None):
            self.ids.append(headers["Nats-Msg-Id"])
            self.stop.set()
            if self.fail:
                raise TimeoutError()
            return SimpleNamespace(stream="CCQ_USAGE", seq=1, duplicate=False)

    store = Store()
    stop = asyncio.Event()
    failed = JetStream(True, stop)
    await deliver_outbox(store, EventPublisher(failed), stop)
    assert store.delivered == []

    stop = asyncio.Event()
    success = JetStream(False, stop)
    await deliver_outbox(store, EventPublisher(success), stop)
    assert store.delivered == ["usage-1"]
    assert failed.ids == success.ids == ["usage-1"]


def test_cpu_meter_samples_dedicated_process_and_detects_exit(monkeypatch):
    from model_gateway import cpu_meter

    class Process:
        running = True

        def name(self):
            return "llama-server.exe"

        def create_time(self):
            return 42

        def is_running(self):
            return self.running

        def cpu_times(self):
            return SimpleNamespace(user=3.0, system=1.5)

    process = Process()
    monkeypatch.setattr(cpu_meter.psutil, "Process", lambda pid: process)
    meter = cpu_meter.ProcessCpuMeter(123)
    assert meter.read() == 4.5
    process.running = False
    with pytest.raises(RuntimeError, match="no longer running"):
        meter.read()


def test_usage_receipt_round_trips_through_the_existing_usage_stream_contract():
    bus_event = usage_to_bus_event(receipt(), received_at=OCCURRED_AT)
    assert bus_event.type == USAGE_EVENT_TYPE
    assert bus_event.subject == "ccq.events.model_gateway"
    assert bus_event.subject_token == SUBSCRIBER_TOKEN
    assert bus_event.payload["quantity"] == "1200.0"

    result = usage_receipt_from_bus_event(bus_event)
    assert result == {
        **receipt(),
        "quantity": "1200.0",
    }


@pytest.mark.asyncio
async def test_publisher_routes_receipts_to_the_existing_usage_stream():
    class JetStream:
        async def publish(self, subject, data, headers=None, timeout=None):
            self.published = (subject, data, headers, timeout)
            return SimpleNamespace(stream="CCQ_USAGE", seq=1, duplicate=False)

    js = JetStream()
    result = await publish_usage_receipt(EventPublisher(js), receipt())
    subject, raw, headers, _ = js.published

    assert subject == "ccq.usage.model_gateway"
    assert headers["Nats-Msg-Id"] == "usage-1"
    assert result.stream == "CCQ_USAGE"
    assert BusEvent.model_validate_json(raw).type == USAGE_EVENT_TYPE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "level", "message"),
    [
        ("recorded", logging.INFO, "Cost receipt recorded successfully."),
        ("duplicate", logging.INFO, "Cost receipt already recorded; counters checked."),
        ("set_aside", logging.ERROR, "Cost receipt set aside; inspect bad_receipts for the reason."),
    ],
)
async def test_usage_worker_logs_receipt_outcome(monkeypatch, caplog, status, level, message):
    monkeypatch.setattr(event_consumer, "handle_safely", lambda *args: {"status": status})
    worker = event_consumer.make_usage_worker(
        object(), prices={}, budgets={}, usd_to_ngn=1,
        connection_factory=lambda: nullcontext(object()), redis_client=object(),
    )
    with caplog.at_level(logging.INFO, logger="cost_tracker.event_consumer"):
        await worker._handler(usage_to_bus_event(receipt()))

    assert [(record.levelno, record.message) for record in caplog.records] == [(level, message)]
    assert SUBSCRIBER_TOKEN not in caplog.text


@pytest.mark.asyncio
async def test_usage_worker_does_not_log_success_when_processing_fails(monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("processing failed")

    monkeypatch.setattr(event_consumer, "handle_safely", fail)
    worker = event_consumer.make_usage_worker(
        object(), prices={}, budgets={}, usd_to_ngn=1,
        connection_factory=lambda: nullcontext(object()), redis_client=object(),
    )
    with caplog.at_level(logging.INFO, logger="cost_tracker.event_consumer"):
        with pytest.raises(RuntimeError, match="processing failed"):
            await worker._handler(usage_to_bus_event(receipt()))
    assert "recorded successfully" not in caplog.text


def test_usage_stream_consumer_rejects_non_receipt_events():
    event = BusEvent(
        event_id="not-a-receipt",
        source="model_gateway",
        type="model.response",
        occurred_at=OCCURRED_AT,
        received_at=OCCURRED_AT,
        subject_token=SUBSCRIBER_TOKEN,
    )
    with pytest.raises(Reject, match="UNSUPPORTED_USAGE_EVENT"):
        usage_receipt_from_bus_event(event)


def test_usage_receipt_rejects_identifiers_in_subscriber_reference():
    with pytest.raises(ValueError, match="identifier"):
        usage_to_bus_event(receipt(subscriber_ref="08031234567"))


def test_bus_receipt_with_identifier_is_sanitized_and_set_aside():
    event = usage_to_bus_event(receipt())
    unsafe_event = event.model_copy(update={"payload": {**event.payload, "agent": "a@b.com"}})

    sanitized = usage_receipt_from_bus_event(unsafe_event)
    assert sanitized["agent"] == "[HIDDEN]"
    assert sanitized["_identifier_rejected"] is True
    assert "a@b.com" not in str(sanitized)


def test_bad_receipt_sanitizer_redacts_nested_identifier_values():
    assert redact_identifiers({
        "subscriber_ref": "08031234567",
        "22123456789": 1,
        "nested": ["safe", "a@b.com", 22123456789],
    }) == {
        "subscriber_ref": "[HIDDEN]",
        "[HIDDEN]": 1,
        "nested": ["safe", "[HIDDEN]", "[HIDDEN]"],
    }


class FakeRedis:
    def __init__(self):
        self.seen = set()
        self.values = {}

    def eval(self, script, key_count, spend, quota, marker, cost, quantity):
        assert "SET" in script and "INCRBY" in script
        assert key_count == 3
        if marker in self.seen:
            return 0
        self.seen.add(marker)
        self.values[spend] = self.values.get(spend, 0) + int(cost)
        self.values[quota] = self.values.get(quota, 0) + int(quantity)
        return 1


def test_counter_updates_are_idempotent_for_jetstream_redelivery():
    client = FakeRedis()
    row = {
        "event_id": "usage-1",
        "occurred_at": OCCURRED_AT,
        "subscriber_ref": SUBSCRIBER_TOKEN,
        "unit": "tokens",
        "cost_ngn": Decimal("12.3456"),
        "quantity": Decimal("1200"),
    }

    add_to_counters(client, row)
    add_to_counters(client, row)

    assert client.values == {
        day_key(OCCURRED_AT): 123456,
        quota_key(SUBSCRIBER_TOKEN, OCCURRED_AT, "tokens"): 1_200_000,
    }
    assert event_key("usage-1") in client.seen


def test_duplicate_ledger_receipt_repairs_counters_from_persisted_values(monkeypatch):
    client = FakeRedis()
    persisted = {}

    def write_row(connection, row):
        assert connection is not None
        if row["event_id"] in persisted:
            return False
        persisted[row["event_id"]] = row
        return True

    def saved_counters(connection, event_id):
        assert connection is not None
        row = persisted[event_id]
        return {
            key: row[key]
            for key in ("event_id", "occurred_at", "quantity", "unit", "subscriber_ref", "cost_ngn")
        }

    def fake_price(event, prices, rate):
        assert event.event_id == "usage-1" and prices == {} and rate == 1
        return {"cost_ngn": Decimal("12.3456")}

    monkeypatch.setattr(consumer, "price_event", fake_price)
    monkeypatch.setattr(
        consumer,
        "build_ledger_row",
        lambda event, priced: {
            "event_id": event.event_id,
            "occurred_at": event.occurred_at,
            "quantity": Decimal(str(event.quantity)),
            "unit": event.unit,
            "subscriber_ref": event.subscriber_ref,
            "cost_ngn": priced["cost_ngn"],
        },
    )
    monkeypatch.setattr(consumer, "write_ledger_row", write_row)
    monkeypatch.setattr(consumer, "load_ledger_counters", saved_counters)

    raw = receipt()
    assert consumer.handle_receipt(raw, {}, {}, object(), client, 1)["status"] == "recorded"
    assert consumer.handle_receipt(
        {**raw, "quantity": 2400}, {}, {}, object(), client, 1
    )["status"] == "duplicate"
    assert client.values[quota_key(SUBSCRIBER_TOKEN, OCCURRED_AT, "tokens")] == 1_200_000
