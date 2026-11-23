from __future__ import annotations

import asyncio
from datetime import date, datetime, time, timedelta, timezone

from event_bus import EventPublisher
from .nats import publish_daily_run

WAT = timezone(timedelta(hours=1))


async def run_once(publisher: EventPublisher, run_date: date | None = None) -> str:
    effective_date = run_date or datetime.now(WAT).date()
    stable_run_id = f"run-{effective_date.isoformat()}-scheduled"
    await publish_daily_run(publisher, effective_date, run_id=stable_run_id)
    return stable_run_id


async def run_daily_schedule(
    publisher: EventPublisher,
    stop: asyncio.Event,
    *,
    run_hour: int = 8,
) -> None:
    """Publish once for each WAT calendar day. Reconciliation is handled by JetStream."""
    published: set[date] = set()
    while not stop.is_set():
        now = datetime.now(WAT)
        today = now.date()
        opens = datetime.combine(today, time(run_hour, 0), tzinfo=WAT)
        if now >= opens and today not in published:
            await run_once(publisher, today)
            published.add(today)
        tomorrow = today + timedelta(days=1)
        if now.date() == tomorrow:
            published.discard(today - timedelta(days=1))
        try:
            await asyncio.wait_for(stop.wait(), timeout=30)
        except asyncio.TimeoutError:
            continue
