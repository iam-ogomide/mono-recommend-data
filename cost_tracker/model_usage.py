"""Persist model measurements and a durable Cost Tracker receipt outbox."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Callable

from audit_logs.audit_log import looks_like_identifier
from event_bus import EventBusUnavailable, EventPublisher, IdentifierInEvent
import psycopg

from .event_consumer import publish_usage_receipt, usage_to_bus_event
from .usage_event import UsageEvent

_TOKEN = re.compile(r"subtok_[0-9a-f]{24}")
logger = logging.getLogger(__name__)


class PostgresModelUsage:
    def __init__(self, connect: Callable[[], Any]):
        self._connect = connect

    def record(self, event: dict, run_id: str, subscriber_token: str, plan: str) -> None:
        if not _TOKEN.fullmatch(subscriber_token):
            raise ValueError("Invalid subscriber token")
        for field in ("event_id", "agent", "model_version", "route", "reason"):
            value = event.get(field)
            if not isinstance(value, str) or not value or looks_like_identifier(value):
                raise ValueError(f"Invalid usage field: {field}")
        if looks_like_identifier(run_id):
            raise ValueError("Invalid run ID")
        cpu_seconds = event.get("cpu_seconds")
        receipts = []
        if event["route"] == "local" and cpu_seconds is not None:
            receipts.append(UsageEvent(
                event_id=event["event_id"], occurred_at=event["ts"],
                source="model_gateway", tier="local", item=event["model_version"],
                quantity=cpu_seconds, unit="cpu_seconds", plan=plan,
                subscriber_ref=subscriber_token, agent=event["agent"], run_id=run_id,
            ))
        elif event["route"] == "external":
            for direction in ("input", "output"):
                quantity = event.get(f"{direction}_tokens")
                if quantity is None:
                    logger.warning("Model cost receipt missing: %s token count unavailable run_id=%s", direction, run_id)
                    continue
                receipts.append(UsageEvent(
                    event_id=f"{event['event_id']}-{direction}", occurred_at=event["ts"],
                    source="model_gateway", tier="external", item=f"external-llm:{direction}",
                    quantity=quantity, unit="tokens", plan=plan,
                    subscriber_ref=subscriber_token, agent=event["agent"], run_id=run_id,
                ))
        elif event["route"] == "local":
            logger.warning("Model cost receipt missing: CPU measurement unavailable run_id=%s", run_id)
        for receipt in receipts:
            usage_to_bus_event(receipt)
        values = (
            event["event_id"], event["ts"], run_id, subscriber_token,
            event["agent"], event["model_version"], event["route"], event["ok"],
            event["reason"], event.get("input_tokens"), event.get("output_tokens"),
            event.get("latency_ms", None), cpu_seconds,
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO model_usage
                   (event_id, occurred_at, run_id, subscriber_token, agent, model,
                    route, ok, reason, input_tokens, output_tokens, elapsed_seconds, cpu_seconds)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s / 1000.0, %s)
                   ON CONFLICT (event_id) DO NOTHING""",
                values,
            )
            for receipt in receipts:
                conn.execute(
                    """INSERT INTO model_usage_outbox (event_id, receipt)
                       VALUES (%s, %s::jsonb) ON CONFLICT (event_id) DO NOTHING""",
                    (receipt.event_id, receipt.model_dump_json()),
                )

    def pending(self) -> list[tuple[str, dict]]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT event_id, receipt FROM model_usage_outbox "
                "WHERE delivered_at IS NULL ORDER BY event_id LIMIT 100"
            ).fetchall()

    def mark_delivered(self, event_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE model_usage_outbox SET delivered_at = now() WHERE event_id = %s",
                (event_id,),
            )


async def deliver_outbox(usage: PostgresModelUsage, publisher: EventPublisher, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            rows = await asyncio.to_thread(usage.pending)
            for event_id, receipt in rows:
                await publish_usage_receipt(publisher, receipt)
                await asyncio.to_thread(usage.mark_delivered, event_id)
        except (psycopg.Error, EventBusUnavailable, IdentifierInEvent, ValueError) as exc:
            logger.warning("Cost receipt delivery pending: error=%s", type(exc).__name__)
        try:
            await asyncio.wait_for(stop.wait(), timeout=2)
        except asyncio.TimeoutError:
            continue
