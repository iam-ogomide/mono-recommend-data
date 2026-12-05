from dataclasses import replace
from datetime import date, datetime, timezone

import pytest

from agents.concierge.agent import PlanTier
from agents.recommendation.agent import ScriptedLLM
from core import BureauSnapshot
from event_bus import BusEvent, Reject
from orchestrator.agent_workflow import AgentPlaybook, AgentWorkflowDispatcher
from orchestrator.nats import ORCHESTRATOR_AGENT_EVENT_TYPE, make_agent_test_worker
from orchestrator.store import InMemoryOrchestratorStore
from orchestrator.subscriber_adapters import (
    SYNTHETIC_SUBSCRIBER_TOKEN,
    SubscriberDataUnavailable,
    SyntheticSubscriber,
    SyntheticSubscriberAdapters,
    sample_subscriber_adapters,
)


def _dispatcher():
    return AgentWorkflowDispatcher(lambda _agent, _version: ScriptedLLM([]))


def test_adapters_map_one_subscriber_to_agent_specific_facts():
    adapters = sample_subscriber_adapters()
    recommendation = adapters.recommendation(SYNTHETIC_SUBSCRIBER_TOKEN)
    guardian = adapters.guardian(SYNTHETIC_SUBSCRIBER_TOKEN)
    income = adapters.income(SYNTHETIC_SUBSCRIBER_TOKEN)
    plan, tools = adapters.concierge(SYNTHETIC_SUBSCRIBER_TOKEN)

    assert recommendation == [{
        "trigger_code": "SCORE_DROP", "bureau": "CRC", "previous_score": 640,
        "current_score": 618, "points_dropped": 22,
        "previous_snapshot_date": "2026-09-30", "current_snapshot_date": "2026-10-31",
    }]
    assert guardian == [{
        "trigger_code": "NEW_CREDIT_ITEM", "bureau": "CRC", "item_type": "LOAN",
        "item_date": "2026-10-12", "first_seen_date": "2026-10-31", "amount_band": "UNKNOWN",
    }]
    assert income["total_money_in"] == 1350000
    assert income["period_start"] == "2026-08-01"
    assert plan is PlanTier.STANDARD
    assert tools["credit.get_answer_pack"]["score"] == 618
    assert tools["repayment.get_schedule"]["next_amount"] == 15000
    assert "income.get_insight_summary" not in tools
    assert "knowledge.search" not in tools


def test_subscriber_isolation_and_missing_data_fail_closed():
    adapters = sample_subscriber_adapters()
    with pytest.raises(SubscriberDataUnavailable, match="SYNTHETIC_SUBSCRIBER_NOT_FOUND"):
        adapters.income("subtok_" + "1" * 24)

    current = BureauSnapshot(
        subscriber_id="SYNTHETIC-OTHER", bureau="CRC", snapshot_date=date(2026, 10, 31), score=700
    )
    second = SyntheticSubscriber(subscriber_id="SYNTHETIC-OTHER", plan=PlanTier.ENTRY, current=current)
    second_adapters = SyntheticSubscriberAdapters({"second": second})
    _, tools = second_adapters.concierge("second")
    assert tools["credit.get_answer_pack"]["score"] == 700
    assert "repayment.get_schedule" not in tools
    assert "credit.get_snapshot_diff" not in tools
    with pytest.raises(SubscriberDataUnavailable, match="ITEM_HISTORY_UNAVAILABLE"):
        second_adapters.guardian("second")
    with pytest.raises(SubscriberDataUnavailable, match="INCOME_SUMMARY_UNAVAILABLE"):
        second_adapters.income("second")
    with pytest.raises(SubscriberDataUnavailable, match="REPAYMENTS_OR_HISTORY_UNAVAILABLE"):
        second_adapters.recommendation("second")


def test_guardian_uses_comparable_item_history_not_a_missing_baseline():
    adapters = sample_subscriber_adapters()
    original = adapters._subscriber(SYNTHETIC_SUBSCRIBER_TOKEN)
    current_items = original.current_items
    assert current_items is not None
    prior_items = original.previous_items
    assert prior_items is not None
    old_item = replace(current_items.items[0], item_date=date(2026, 9, 1))
    same = replace(
        original,
        previous_items=replace(prior_items, items=(old_item,)),
        current_items=replace(current_items, items=(old_item,)),
    )
    same_adapters = SyntheticSubscriberAdapters({"same": same})
    assert same_adapters.guardian("same") == []

    other_history = replace(prior_items, subscriber_id="SYNTHETIC-OTHER")
    with pytest.raises(SubscriberDataUnavailable, match="ITEM_HISTORY_NOT_COMPARABLE"):
        SyntheticSubscriberAdapters({"bad": replace(original, previous_items=other_history)}).guardian("bad")


def test_income_mapper_drops_identifiers_and_other_unapproved_fields():
    adapters = sample_subscriber_adapters()
    original = adapters._subscriber(SYNTHETIC_SUBSCRIBER_TOKEN)
    record = replace(original, income_payload={
        **original.income_payload,
        "accountNumber": "0123456789",
        "salary": {"narration": ["sample narration"]},
        "eligibleAmount": 999999,
    })
    facts = SyntheticSubscriberAdapters({"one": record}).income("one")
    assert facts["avg_monthly_income"] == 450000
    assert "accountNumber" not in facts
    assert "salary" not in facts
    assert "eligibleAmount" not in facts


def test_no_comparable_score_data_never_uses_another_subscriber_snapshot():
    current = BureauSnapshot(
        subscriber_id="SYNTHETIC-ONE", bureau="CRC", snapshot_date=date(2026, 10, 31), score=700
    )
    previous = BureauSnapshot(
        subscriber_id="SYNTHETIC-TWO", bureau="CRC", snapshot_date=date(2026, 9, 30), score=800
    )
    record = SyntheticSubscriber(
        subscriber_id="SYNTHETIC-ONE", plan=PlanTier.ENTRY, current=current, previous=previous
    )
    adapters = SyntheticSubscriberAdapters({"one": record})
    with pytest.raises(SubscriberDataUnavailable, match="PREVIOUS_SNAPSHOT_NOT_COMPARABLE"):
        adapters.concierge("one")


def test_subscriber_income_flows_through_writer_and_reviewer():
    from agents.income_insight.agent import GOLDEN

    def client_factory(agent, version):
        assert version
        if agent == "income":
            return ScriptedLLM([GOLDEN[0][2]])
        if agent == "reviewer":
            return ScriptedLLM(['{"verdict":"pass","reasons":[]}'])
        return ScriptedLLM([])

    result = AgentWorkflowDispatcher(client_factory).dispatch_subscriber(
        "income_insight", SYNTHETIC_SUBSCRIBER_TOKEN, sample_subscriber_adapters()
    )
    reviewed = result["results"][0]
    assert reviewed["draft"]["origin"] == "model"
    assert reviewed["draft"]["trigger_facts"]["avg_monthly_income"] == 450000
    assert reviewed["review"]["verdict"] == "pass"
    assert reviewed["needs_human"] is False


@pytest.mark.parametrize("agent", [item.value for item in AgentPlaybook if item is not AgentPlaybook.REPAYMENT_COACH])
def test_dispatcher_runs_each_agent_with_subscriber_adapters(agent):
    result = _dispatcher().dispatch_subscriber(agent, SYNTHETIC_SUBSCRIBER_TOKEN, sample_subscriber_adapters())
    assert result["agent"] == agent
    assert result["outcome"] == "COMPLETED"
    if agent == AgentPlaybook.CONCIERGE.value:
        assert result["reply"]["facts_used"]
        assert result["needs_human"]
    else:
        assert len(result["results"]) == 1
        assert result["results"][0]["needs_human"]


@pytest.mark.asyncio
async def test_subscriber_event_routes_through_orchestrator_without_sending_facts():
    store = InMemoryOrchestratorStore()
    worker = make_agent_test_worker(None, store, _dispatcher(), publisher=object())
    now = datetime(2026, 11, 20, tzinfo=timezone.utc)
    event = BusEvent(
        event_id="subscriber-agent-1", source="orchestrator", type=ORCHESTRATOR_AGENT_EVENT_TYPE,
        occurred_at=now, received_at=now, subject_token=SYNTHETIC_SUBSCRIBER_TOKEN,
        payload={"agent": "income_insight", "source": "synthetic_subscriber"},
    )
    await worker._handler(event)
    row = store.get_subscriber_run("agent-test-subscriber-agent-1", SYNTHETIC_SUBSCRIBER_TOKEN)
    assert row is not None
    assert row.status.value == "COMPLETED"
    assert row.result["results"][0]["draft"]["trigger_facts"]["avg_monthly_income"] == 450000

    invalid = event.model_copy(update={"event_id": "subscriber-agent-2", "payload": {
        "agent": "income_insight", "source": "synthetic_subscriber", "avg_monthly_income": 1,
    }})
    with pytest.raises(Reject, match="INVALID_SYNTHETIC_SUBSCRIBER_REQUEST"):
        await worker._handler(invalid)
