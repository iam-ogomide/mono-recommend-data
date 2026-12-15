"""End-to-end playbook suite: BusEvent -> worker -> orchestrator -> agent -> reviewer -> run store.

    pytest e2e -q                      # in-memory store, scripted models
    pytest e2e -q --stores=real        # Postgres (set CCQ_PG_DSN and CCQ_SCHEMA_SQL)
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import pytest

from event_bus import BusEvent, RetryLater, Reject
from orchestrator.agent_workflow import AgentPlaybook
from orchestrator.nats import ORCHESTRATOR_AGENT_EVENT_TYPE, make_agent_test_worker
from orchestrator.store import InMemoryOrchestratorStore, PostgresOrchestratorStore
from orchestrator.subscriber_adapters import SYNTHETIC_SUBSCRIBER_TOKEN
from orchestrator.test_agent_workflow import _dispatcher

AGENTS = [a.value for a in AgentPlaybook]
NOW = datetime(2026, 11, 20, tzinfo=timezone.utc)
RAW_ID = re.compile(r"(?<!\d)\d{11}(?!\d)")


@pytest.fixture
def store(request):
    if request.config.getoption("--stores") == "real":
        import psycopg
        dsn = os.environ["CCQ_PG_DSN"]
        s = PostgresOrchestratorStore(lambda: psycopg.connect(dsn))
        s.setup(open(os.environ["CCQ_SCHEMA_SQL"], encoding="utf-8").read())
        return s
    return InMemoryOrchestratorStore()


def make_event(event_id, agent, *, token=SYNTHETIC_SUBSCRIBER_TOKEN,
               etype=ORCHESTRATOR_AGENT_EVENT_TYPE, extra=None):
    payload = {"agent": agent, "source": "synthetic_subscriber"}
    if agent == AgentPlaybook.REPAYMENT_COACH.value:
        payload["repayment_event"] = "pause"
    payload.update(extra or {})
    return BusEvent(event_id=event_id, source="orchestrator", type=etype,
                    occurred_at=NOW, received_at=NOW, subject_token=token, payload=payload)


async def deliver(store, event):
    dispatcher, _ = _dispatcher()
    worker = make_agent_test_worker(None, store, dispatcher, publisher=object())
    await worker._handler(event)


def the_run(store, event_id):
    run = store.get_run(f"agent-test-{event_id}")
    if run is None and hasattr(store, "runs") and len(store.runs) == 1:
        run = next(iter(store.runs.values()))
    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", AGENTS)
async def test_every_agent_completes_through_the_orchestrator(store, agent):
    ev = make_event(f"e2e-{agent}", agent)
    await deliver(store, ev)
    run = the_run(store, ev.event_id)
    assert run is not None, "no run was recorded"
    assert run.status.value == "COMPLETED"
    assert not RAW_ID.search(repr(run)), "raw identifier leaked into the run record"


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", AGENTS)
async def test_per_agent_stop_switch_defers_and_runs_nothing(store, agent):
    store.set_stopped(f"{agent}_agent_stopped", True)
    with pytest.raises(RetryLater):
        await deliver(store, make_event(f"e2e-stop-{agent}", agent))


@pytest.mark.asyncio
async def test_global_stop_switch_defers(store):
    store.set_stopped("all_agents_stopped", True)
    with pytest.raises(RetryLater):
        await deliver(store, make_event("e2e-global-stop", AGENTS[0]))


@pytest.mark.asyncio
async def test_missing_subject_token_is_rejected(store):
    with pytest.raises(Reject):
        await deliver(store, make_event("e2e-no-token", AGENTS[0], token=None))


@pytest.mark.asyncio
async def test_unknown_agent_is_rejected(store):
    with pytest.raises(Reject):
        await deliver(store, make_event("e2e-unknown", "not_an_agent"))


@pytest.mark.asyncio
async def test_unsupported_event_type_is_rejected(store):
    with pytest.raises(Reject):
        await deliver(store, make_event("e2e-badtype", AGENTS[0], etype="something.else"))


@pytest.mark.asyncio
async def test_event_carrying_an_identifier_is_refused_before_any_run(store):
    ev = make_event("e2e-bvn", AGENTS[0], extra={"bvn": "12345678901"})
    with pytest.raises(Exception):
        await deliver(store, ev)
    assert the_run(store, ev.event_id) is None


@pytest.mark.asyncio
async def test_unknown_subscriber_does_not_complete(store):
    ev = make_event("e2e-ghost", AGENTS[0], token="subtok_ffffffffffffffffffffffff")
    with pytest.raises(Reject):
        await deliver(store, ev)