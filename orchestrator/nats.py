from __future__ import annotations

import hashlib
import asyncio
import logging
from datetime import date, datetime, timezone
from typing import Any, Callable, Protocol
from uuid import uuid4

from event_bus import (
    BusEvent,
    EventPublisher,
    EventWorker,
    Reject,
    RetryLater,
)

ORCHESTRATOR_EVENT_TYPE = "orchestrator.daily.requested"
ORCHESTRATOR_DURABLE = "recommendation-orchestrator"
ORCHESTRATOR_TEST_DURABLE = "recommendation-orchestrator-gateway-test"
ORCHESTRATOR_TEST_SUBJECT = "ccq.events.orchestrator_test"
ORCHESTRATOR_EXISTING_DURABLE = "recommendation-orchestrator-existing-gateway"
ORCHESTRATOR_EXISTING_SUBJECT = "ccq.events.orchestrator_existing_gateway"
logger = logging.getLogger(__name__)


class ManagedRunService(Protocol):
    def start_run(
        self,
        run_date: date,
        *,
        trigger: str = "daily",
        run_id: str | None = None,
        due_subscriber_ids: list[str] | None = None,
    ) -> Any: ...

    def run(self, run_id: str) -> Any: ...


def daily_run_to_bus_event(
    run_date: date,
    *,
    run_id: str | None = None,
    occurred_at: datetime | None = None,
) -> BusEvent:
    """Convert a schedule request to a PII-free, deduplicatable bus event."""
    stable_run_id = run_id or f"run-{run_date.isoformat()}-{uuid4().hex[:8]}"
    event_id = "daily-" + hashlib.sha256(stable_run_id.encode("ascii")).hexdigest()[:24]
    stamp = occurred_at or datetime.now(timezone.utc)
    return BusEvent(
        event_id=event_id,
        source="orchestrator",
        type=ORCHESTRATOR_EVENT_TYPE,
        occurred_at=stamp,
        received_at=stamp,
        entity_id=stable_run_id,
        payload={
            "run_id": stable_run_id,
            "run_date": run_date.isoformat(),
        },
    )


async def publish_daily_run(
    publisher: EventPublisher,
    run_date: date,
    *,
    run_id: str | None = None,
) -> Any:
    event = daily_run_to_bus_event(run_date, run_id=run_id)
    return await publisher.publish_to("ccq.events.orchestrator", event)


def make_orchestrator_worker(
    js,
    service: ManagedRunService,
    *,
    publisher: EventPublisher | None = None,
    on_run_created: Callable[[date, str], None] | None = None,
    on_run_finished: Callable[[str, str], None] | None = None,
    offload_run: bool = False,
    durable: str = ORCHESTRATOR_DURABLE,
    subject: str = "ccq.events.orchestrator",
) -> EventWorker:
    publisher = publisher or EventPublisher(js)

    async def handle(event: BusEvent) -> None:
        if event.type != ORCHESTRATOR_EVENT_TYPE:
            raise Reject("UNSUPPORTED_ORCHESTRATOR_EVENT")

        event.assert_no_identifiers()
        run_id = event.payload.get("run_id")
        run_date_value = event.payload.get("run_date")
        if not isinstance(run_id, str) or not isinstance(run_date_value, str):
            raise Reject("INVALID_ORCHESTRATOR_EVENT")

        try:
            run_date = date.fromisoformat(run_date_value)
        except ValueError:
            raise Reject("INVALID_RUN_DATE")

        try:
            logger.info("Run request received: run_id=%s date=%s", run_id, run_date)
            run = service.start_run(
                run_date,
                trigger="nats-daily",
                run_id=run_id,
            )
            if on_run_created is not None:
                on_run_created(run_date, run.run_id)
            logger.info("Run processing started: run_id=%s", run.run_id)
            if offload_run:
                running = asyncio.create_task(asyncio.to_thread(service.run, run.run_id))
                try:
                    completed = await asyncio.shield(running)
                except asyncio.CancelledError:
                    await running
                    raise
            else:
                completed = service.run(run.run_id)
        except RuntimeError as exc:
            reason = str(exc)
            if reason in ("ALL_AGENTS_STOPPED", "DAILY_RUNS_STOPPED", "RECOMMENDATION_AGENT_STOPPED"):
                logger.warning("Run delayed: run_id=%s reason=%s; retrying", run_id, reason)
                raise RetryLater(delay=60)
            logger.error("Run processing failed: run_id=%s error=%s; retrying", run_id, type(exc).__name__)
            raise RetryLater(delay=5)
        except Exception as exc:
            logger.error("Run processing failed: run_id=%s error=%s; retrying", run_id, type(exc).__name__)
            raise RetryLater(delay=5)

        if getattr(completed, "status", None) is not None:
            status = getattr(completed.status, "value", str(completed.status))
            if on_run_finished is not None:
                on_run_finished(run_id, status)
            if status == "FAILED":
                logger.error("Run finished: run_id=%s status=%s", run_id, status)
                return
            logger.info("Run finished: run_id=%s status=%s", run_id, status)

    return EventWorker(
        js,
        stream="CCQ_EVENTS",
        durable=durable,
        subject=subject,
        handler=handle,
        publisher=publisher,
    )
