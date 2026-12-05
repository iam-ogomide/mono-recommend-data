"""Publish one synthetic agent-playbook request to the dedicated test NATS server."""
from __future__ import annotations

import argparse
import asyncio
import os
from datetime import datetime, timezone
from uuid import uuid4

import nats
from dotenv import load_dotenv

from event_bus import BusEvent, EventPublisher, ensure_streams
from orchestrator.nats import ORCHESTRATOR_AGENT_EVENT_TYPE, ORCHESTRATOR_AGENT_TEST_SUBJECT
from orchestrator.agent_workflow import AgentPlaybook

SYNTHETIC_TOKEN = "subtok_000000000000000000000000"

SYNTHETIC_REQUESTS = {
    AgentPlaybook.RECOMMENDATION.value: {
        "trigger_code": "SCORE_DROP",
        "bureau": "CRC",
        "previous_score": 640,
        "current_score": 618,
        "points_dropped": 22,
        "previous_snapshot_date": "2026-09-30",
        "current_snapshot_date": "2026-10-31",
    },
    AgentPlaybook.IDENTITY_GUARDIAN.value: {
        "bureau": "CRC",
        "item_type": "LOAN",
        "item_date": "2026-11-18",
        "first_seen_date": "2026-11-20",
        "amount_band": "UNKNOWN",
    },
    AgentPlaybook.INCOME_INSIGHT.value: {
        "avg_monthly_income": 450000,
        "total_money_in": 1350000,
        "total_money_out": 1230000,
        "recurring_expenses": 180000,
        "dbr": 32,
        "period_start": "2026-08-01",
        "period_end": "2026-10-31",
    },
    AgentPlaybook.CONCIERGE.value: {
        "question": "Why did my score drop?",
        "plan": "standard",
    },
    AgentPlaybook.REPAYMENT_COACH.value: {"repayment_event": "failed"},
}


async def publish(
    agent: str, url: str, *, subscriber: bool = False, repayment_event: str = "failed",
) -> str:
    event_id = f"playbook-{uuid4().hex}"
    if agent == AgentPlaybook.REPAYMENT_COACH.value:
        payload = {"agent": agent, "repayment_event": repayment_event}
        if subscriber:
            payload["source"] = "synthetic_subscriber"
    else:
        payload = (
            {"agent": agent, "source": "synthetic_subscriber"}
            if subscriber else {"agent": agent, **SYNTHETIC_REQUESTS[agent]}
        )
    event = BusEvent(
        event_id=event_id,
        source="orchestrator",
        type=ORCHESTRATOR_AGENT_EVENT_TYPE,
        occurred_at=datetime.now(timezone.utc),
        received_at=datetime.now(timezone.utc),
        subject_token=SYNTHETIC_TOKEN,
        payload=payload,
    )
    nc = await nats.connect(servers=url)
    try:
        js = nc.jetstream()
        await ensure_streams(js)
        await EventPublisher(js).publish_to(ORCHESTRATOR_AGENT_TEST_SUBJECT, event)
    finally:
        await nc.drain()
    return f"agent-test-{event_id}"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", required=True, choices=[agent.value for agent in AgentPlaybook])
    parser.add_argument(
        "--subscriber", action="store_true",
        help="Read facts for the isolated synthetic subscriber instead of the direct sample request.",
    )
    parser.add_argument(
        "--repayment-event", choices=("reminder", "failed", "pause"),
        help="Synthetic repayment scenario (repayment_coach only; default: failed).",
    )
    args = parser.parse_args()
    if args.repayment_event and args.agent != AgentPlaybook.REPAYMENT_COACH.value:
        parser.error("--repayment-event requires --agent repayment_coach")
    if os.environ.get("ORCHESTRATOR_SYNTHETIC_DATA") != "1":
        raise RuntimeError("Set ORCHESTRATOR_SYNTHETIC_DATA=1 before publishing synthetic agent tests.")
    if os.environ.get("ORCHESTRATOR_AGENT_PLAYBOOK_TESTS") != "1":
        raise RuntimeError("Set ORCHESTRATOR_AGENT_PLAYBOOK_TESTS=1 in the worker before publishing.")
    url = os.environ.get("ORCHESTRATOR_TEST_NATS_URL")
    if not url:
        raise RuntimeError("Set ORCHESTRATOR_TEST_NATS_URL to a dedicated test NATS server.")
    if url == os.environ.get("NATS_URL"):
        raise RuntimeError("Synthetic agent tests require a separate NATS server.")
    run_id = asyncio.run(publish(
        args.agent, url, subscriber=args.subscriber, repayment_event=args.repayment_event or "failed",
    ))
    print(f"Synthetic agent request published; run_id={run_id}")


if __name__ == "__main__":
    main()
