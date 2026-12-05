from datetime import datetime, timezone
import logging

import psycopg
import pytest

from agents.recommendation.agent import ScriptedLLM
from event_bus import BusEvent, RetryLater
from orchestrator.agent_workflow import AgentPlaybook, AgentWorkflowDispatcher
from orchestrator.nats import (
    ORCHESTRATOR_AGENT_EVENT_TYPE,
    make_agent_test_worker,
)
from orchestrator.publish_agent_test import SYNTHETIC_REQUESTS, SYNTHETIC_TOKEN
from orchestrator.store import InMemoryOrchestratorStore


def _dispatcher():
    requested_clients = []

    def client_factory(agent, prompt_version):
        requested_clients.append((agent, prompt_version))
        return ScriptedLLM([])

    return AgentWorkflowDispatcher(client_factory), requested_clients


@pytest.mark.parametrize("agent", [item.value for item in AgentPlaybook if item is not AgentPlaybook.REPAYMENT_COACH])
def test_dispatch_runs_the_selected_writer_and_returns_reviewed_result(agent):
    dispatcher, clients = _dispatcher()
    result = dispatcher.dispatch(
        agent,
        {"agent": agent, **SYNTHETIC_REQUESTS[agent]},
    )

    assert result["agent"] == agent
    assert result["outcome"] == "COMPLETED"
    assert result["needs_human"] is True
    assert any(client_name == "reviewer" for client_name, _ in clients)


def test_dispatch_runs_writer_and_reviewer_with_gateway_clients():
    from agents import income_insight

    requested_clients = []

    def client_factory(agent, _prompt_version):
        requested_clients.append((agent, _prompt_version))
        response = (
            income_insight.agent.GOLDEN[0][2]
            if agent == "income"
            else '{"verdict":"pass","reasons":[]}'
            if agent == "reviewer"
            else ""
        )
        return ScriptedLLM([response])

    dispatcher = AgentWorkflowDispatcher(client_factory)
    result = dispatcher.dispatch(
        AgentPlaybook.INCOME_INSIGHT.value,
        {
            "agent": AgentPlaybook.INCOME_INSIGHT.value,
            **SYNTHETIC_REQUESTS[AgentPlaybook.INCOME_INSIGHT.value],
        },
    )

    assert result["review"]["verdict"] == "pass"
    assert result["mode"] == "enforce"
    assert result["needs_human"] is False
    assert ("income", income_insight.agent.PROMPT_VERSION) in requested_clients
    assert any(agent == "reviewer" for agent, _ in requested_clients)


@pytest.mark.asyncio
async def test_nats_agent_event_runs_through_durable_orchestrator(caplog):
    dispatcher, _ = _dispatcher()
    store = InMemoryOrchestratorStore()
    worker = make_agent_test_worker(None, store, dispatcher, publisher=object())
    event = BusEvent(
        event_id="playbook-test-0001",
        source="orchestrator",
        type=ORCHESTRATOR_AGENT_EVENT_TYPE,
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        received_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        subject_token=SYNTHETIC_TOKEN,
        payload={
            "agent": AgentPlaybook.INCOME_INSIGHT.value,
            **SYNTHETIC_REQUESTS[AgentPlaybook.INCOME_INSIGHT.value],
        },
    )

    with caplog.at_level(logging.INFO, logger="orchestrator.nats"):
        await worker._handler(event)

    run = store.get_run("agent-test-playbook-test-0001")
    subscriber_runs = store.list_subscriber_runs("agent-test-playbook-test-0001")
    assert run is not None
    assert run.status.value == "COMPLETED"
    assert run.trigger == "agent:income_insight"
    assert len(subscriber_runs) == 1
    assert subscriber_runs[0].result["agent"] == "income_insight"
    assert "Agent test started: run_id=agent-test-playbook-test-0001 agent=income_insight" in caplog.text
    assert "agent=income_insight status=COMPLETED" in caplog.text


@pytest.mark.asyncio
async def test_database_error_logs_sqlstate_without_exception_details(caplog):
    class BrokenStore(InMemoryOrchestratorStore):
        def is_stopped(self, switch):
            raise psycopg.errors.UndefinedTable("sensitive database details")

    dispatcher, _ = _dispatcher()
    worker = make_agent_test_worker(None, BrokenStore(), dispatcher, publisher=object())
    event = BusEvent(
        event_id="playbook-database-error", source="orchestrator",
        type=ORCHESTRATOR_AGENT_EVENT_TYPE,
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        received_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        subject_token=SYNTHETIC_TOKEN,
        payload={"agent": AgentPlaybook.INCOME_INSIGHT.value},
    )

    with caplog.at_level(logging.INFO, logger="orchestrator.nats"):
        with pytest.raises(psycopg.errors.UndefinedTable):
            await worker._handler(event)

    assert "error=UndefinedTable sqlstate=42P01" in caplog.text
    assert "sensitive database details" not in caplog.text


@pytest.mark.asyncio
async def test_nats_agent_event_respects_global_stop_switch():
    dispatcher, _ = _dispatcher()
    store = InMemoryOrchestratorStore()
    store.set_stopped("all_agents_stopped", True)
    worker = make_agent_test_worker(None, store, dispatcher, publisher=object())
    event = BusEvent(
        event_id="playbook-stopped-0001",
        source="orchestrator",
        type=ORCHESTRATOR_AGENT_EVENT_TYPE,
        occurred_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        received_at=datetime(2026, 11, 20, tzinfo=timezone.utc),
        subject_token=SYNTHETIC_TOKEN,
        payload={
            "agent": AgentPlaybook.CONCIERGE.value,
            **SYNTHETIC_REQUESTS[AgentPlaybook.CONCIERGE.value],
        },
    )

    with pytest.raises(RetryLater):
        await worker._handler(event)

    assert not store.runs
    assert not store.subscriber_runs
