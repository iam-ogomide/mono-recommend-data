"""Publish a gateway test run to the selected NATS server."""
from __future__ import annotations

import argparse
import asyncio
import os
from datetime import date
from uuid import uuid4

import nats
from dotenv import load_dotenv

from event_bus import EventPublisher, ensure_streams
from orchestrator.nats import ORCHESTRATOR_EXISTING_SUBJECT, ORCHESTRATOR_TEST_SUBJECT, daily_run_to_bus_event


async def publish(run_date: date, url: str, *, existing: bool = False) -> str:
    run_id = f"gateway-test-{run_date.isoformat()}-{uuid4().hex[:8]}"
    nc = await nats.connect(servers=url)
    try:
        js = nc.jetstream()
        if existing:
            await js.stream_info("CCQ_EVENTS")
        else:
            await ensure_streams(js)
        await EventPublisher(js).publish_to(
            ORCHESTRATOR_EXISTING_SUBJECT if existing else ORCHESTRATOR_TEST_SUBJECT,
            daily_run_to_bus_event(run_date, run_id=run_id),
        )
    finally:
        await nc.drain()
    return run_id


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="Run date (YYYY-MM-DD)")
    parser.add_argument("--existing", action="store_true", help="Use the existing NATS server and dedicated subject")
    args = parser.parse_args()
    if args.existing and os.environ.get("ORCHESTRATOR_UNPROTECTED_DATA_TEST") != "1":
        raise RuntimeError("Existing-data testing requires ORCHESTRATOR_UNPROTECTED_DATA_TEST=1.")
    url = os.environ.get("NATS_URL" if args.existing else "ORCHESTRATOR_TEST_NATS_URL")
    if not url:
        raise RuntimeError("Set NATS_URL for existing mode or ORCHESTRATOR_TEST_NATS_URL for synthetic mode.")
    if not args.existing and url == os.environ.get("NATS_URL"):
        raise RuntimeError("Gateway tests require a separate NATS server.")
    print(f"Gateway test request published: {asyncio.run(publish(args.date, url, existing=args.existing))}")


if __name__ == "__main__":
    main()
