import json
from datetime import datetime, timezone

import pytest

from agents.recommendation.agent import ScriptedLLM
from agents.repayment_coach import coach
from event_bus import BusEvent, Reject
from model_gateway.gateway import MemorySink, ModelGateway
from orchestrator.agent_workflow import AgentWorkflowDispatcher
from orchestrator.nats import ORCHESTRATOR_AGENT_EVENT_TYPE, make_agent_test_worker
from orchestrator.repayment_workflow import SyntheticRepaymentWorkflow
from orchestrator.store import InMemoryOrchestratorStore
from orchestrator.subscriber_adapters import SYNTHETIC_SUBSCRIBER_TOKEN


FAILED_MESSAGE = json.dumps({
    "title": "Payment not completed",
    "body": "Your 20,000 repayment on 15 October 2026 did not go through because "
            "there was not enough money in the account. You can ask to pause collections.",
})
REMINDER_MESSAGE = json.dumps({
    "title": "Repayment coming up",
    "body": "A repayment of 20,000 is due on 25 November 2026.",
})


@pytest.mark.parametrize(("scenario", "message", "kind"), [
    ("failed", FAILED_MESSAGE, "failed_help"),
    ("reminder", REMINDER_MESSAGE, "reminder"),
])
def test_synthetic_messages_use_writer_and_independent_reviewer(scenario, message, kind):
    writer = ScriptedLLM([message])
    reviewer = ScriptedLLM(['{"verdict":"pass","reasons":[]}'])
    result = SyntheticRepaymentWorkflow(writer, reviewer).run(
        scenario, SYNTHETIC_SUBSCRIBER_TOKEN, "test-run"
    )
    assert result["draft"]["kind"] == kind
    assert result["draft"]["amount_ngn"] == 20000
    assert result["review"]["verdict"] == "pass"
    assert result["needs_human"] is False
    assert len(writer.calls) == len(reviewer.calls) == 1
    assert SYNTHETIC_SUBSCRIBER_TOKEN not in reviewer.calls[0]["user"]


def test_review_failure_is_held_and_no_draft_is_saved():
    before = len(coach._DRAFTS)
    result = SyntheticRepaymentWorkflow(
        ScriptedLLM([FAILED_MESSAGE]), ScriptedLLM(["invalid", "invalid"])
    ).run("failed", SYNTHETIC_SUBSCRIBER_TOKEN, "test-run")
    assert result["review"]["verdict"] == "unavailable"
    assert result["needs_human"] is True
    assert len(coach._DRAFTS) == before


def test_repayment_writer_and_reviewer_use_model_gateway():
    sink = MemorySink()
    gateway = ModelGateway(
        ScriptedLLM([FAILED_MESSAGE, '{"verdict":"pass","reasons":[]}']), sink=sink
    )
    dispatcher = AgentWorkflowDispatcher(gateway.client)
    result = dispatcher.dispatch(
        "repayment_coach", {"repayment_event": "failed"},
        subject_token=SYNTHETIC_SUBSCRIBER_TOKEN, run_id="test-run",
    )
    assert result["review"]["verdict"] == "pass"
    assert [event["agent"] for event in sink.events] == ["repayment_coach", "reviewer"]
    assert all(event["ok"] for event in sink.events)


def test_reviewer_rejection_requires_human_review():
    result = SyntheticRepaymentWorkflow(
        ScriptedLLM([FAILED_MESSAGE]),
        ScriptedLLM(['{"verdict":"reject","reasons":[{"code":"TONE","quote":"","why":"Review tone"}]}']),
    ).run("failed", SYNTHETIC_SUBSCRIBER_TOKEN, "test-run")
    assert result["review"]["verdict"] == "reject"
    assert result["needs_human"] is True


def test_pause_only_proposes_and_does_not_invoke_models():
    writer, reviewer = ScriptedLLM([]), ScriptedLLM([])
    result = SyntheticRepaymentWorkflow(writer, reviewer).run(
        "pause", SYNTHETIC_SUBSCRIBER_TOKEN, "test-run"
    )
    assert result["draft"]["status"] == "input_required"
    assert result["review"]["verdict"] == "skipped"
    assert result["needs_human"] is True
    assert not writer.calls and not reviewer.calls


def test_unknown_subscriber_scenario_and_unsafe_output_fail_closed():
    workflow = SyntheticRepaymentWorkflow(
        ScriptedLLM(['{"title":"Pay now","body":"Pay now 20,000 on 15 October 2026"}']),
        ScriptedLLM([]),
    )
    with pytest.raises(ValueError, match="SYNTHETIC_SUBSCRIBER_NOT_FOUND"):
        workflow.run("failed", "different-token", "test-run")
    with pytest.raises(ValueError, match="UNKNOWN_REPAYMENT_SCENARIO"):
        workflow.run("other", SYNTHETIC_SUBSCRIBER_TOKEN, "test-run")
    with pytest.raises(coach.AgentError, match="content rules"):
        workflow.run("failed", SYNTHETIC_SUBSCRIBER_TOKEN, "test-run")


@pytest.mark.asyncio
async def test_repayment_event_flows_through_orchestrator_and_persists_result():
    def factory(agent, version):
        if agent == "repayment_coach":
            return ScriptedLLM([FAILED_MESSAGE])
        if version == "repayment_review_v1":
            return ScriptedLLM(['{"verdict":"pass","reasons":[]}'])
        return ScriptedLLM([])

    store = InMemoryOrchestratorStore()
    worker = make_agent_test_worker(None, store, AgentWorkflowDispatcher(factory), publisher=object())
    now = datetime(2026, 11, 20, tzinfo=timezone.utc)
    event = BusEvent(
        event_id="repayment-test", source="orchestrator", type=ORCHESTRATOR_AGENT_EVENT_TYPE,
        occurred_at=now, received_at=now, subject_token=SYNTHETIC_SUBSCRIBER_TOKEN,
        payload={"agent": "repayment_coach", "source": "synthetic_subscriber", "repayment_event": "failed"},
    )
    await worker._handler(event)
    row = store.get_subscriber_run("agent-test-repayment-test", SYNTHETIC_SUBSCRIBER_TOKEN)
    assert row is not None
    assert row.status.value == "COMPLETED"
    assert row.result["draft"]["kind"] == "failed_help"
    assert row.result["review"]["verdict"] == "pass"

    invalid = event.model_copy(update={"event_id": "repayment-extra", "payload": {
        **event.payload, "amount_ngn": 1,
    }})
    with pytest.raises(Reject, match="INVALID_SYNTHETIC_SUBSCRIBER_REQUEST"):
        await worker._handler(invalid)

    pause = event.model_copy(update={"event_id": "repayment-pause", "payload": {
        "agent": "repayment_coach", "repayment_event": "pause",
    }})
    await worker._handler(pause)
    row = store.get_subscriber_run("agent-test-repayment-pause", SYNTHETIC_SUBSCRIBER_TOKEN)
    assert row is not None
    assert row.result["draft"]["status"] == "input_required"
    assert row.result["needs_human"] is True
