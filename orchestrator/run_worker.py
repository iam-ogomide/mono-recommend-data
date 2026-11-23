"""Run the durable recommendation Orchestrator NATS consumer."""
from __future__ import annotations

import asyncio
import logging
import os

import nats
from dotenv import load_dotenv
from pymongo import MongoClient

from event_bus import ensure_streams
from orchestrator.nats import make_orchestrator_worker
from orchestrator.store import PostgresOrchestratorStore
from orchestrator.locks import RedisRunLock
from orchestrator.scheduler import run_daily_schedule
from event_bus import EventPublisher

load_dotenv()
logger = logging.getLogger(__name__)


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} to start the managed Orchestrator.")
    return value


async def serve() -> None:
    logger.info("Worker starting")
    nats_url = _required_env("NATS_URL")
    orchestrator_dsn = _required_env("ORCHESTRATOR_DATABASE_URL")
    mongo_uri = _required_env("MONGO_URI")
    mongo_db_name = _required_env("MONGO_DB")

    import psycopg
    import runner

    main_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000, tz_aware=True)
    main_db = main_client[mongo_db_name]

    report_uri = os.environ.get("REPORT_MONGO_URI") or mongo_uri
    report_db_name = os.environ.get("REPORT_MONGO_DB") or mongo_db_name
    rebound_uri = os.environ.get("REBOUND_MONGO_URI") or mongo_uri
    rebound_db_name = os.environ.get("REBOUND_MONGO_DB") or mongo_db_name

    report_client = main_client if report_uri == mongo_uri else MongoClient(report_uri, serverSelectionTimeoutMS=5000)
    rebound_client = main_client if rebound_uri == mongo_uri else MongoClient(rebound_uri, serverSelectionTimeoutMS=5000)
    report_db = report_client[report_db_name]
    rebound_db = rebound_client[rebound_db_name]

    names = runner.CollectionNames.from_env()
    names.check_outputs_are_separate_from_inputs()
    llm = runner.GeminiClient(model=_required_env("GEMINI_MODEL")) if os.environ.get("GEMINI_MODEL") else runner.FakeLLM()
    deps = runner.build_mongo_deps(
        main_db,
        report_db,
        rebound_db,
        names,
        llm,
        use_vault=os.environ.get("ORCHESTRATOR_USE_VAULT") == "1",
    )

    store = PostgresOrchestratorStore(lambda: psycopg.connect(orchestrator_dsn))
    state = runner.RunState()
    dry_run = os.environ.get("ORCHESTRATOR_DRY_RUN", "1") == "1"
    publish = os.environ.get("ORCHESTRATOR_AUTO_PUBLISH", "0") == "1"
    now = None

    def process_subscriber(subscriber_id: str, run_date, run_id: str) -> dict:
        return runner.process_one_subscriber(
            subscriber_id,
            run_date,
            run_id,
            deps,
            runner.RunnerConfig(dry_run=dry_run, auto_publish=publish),
            state,
            now or __import__("datetime").datetime.now(runner.timezone.utc),
        ).model_dump(mode="json")

    from orchestrator.service import OrchestratorService
    from subscriber import select_subscribers

    def due_ids(run_date):
        return select_subscribers(
            run_date,
            deps.subscribers,
            deps.step1_cfg,
        ).due

    run_lock = None
    redis_client = None
    if os.environ.get("REDIS_HOST") and os.environ.get("REDIS_PASSWORD"):
        from cost_tracker.redis_client import get_redis
        redis_client = get_redis()
        run_lock = RedisRunLock(redis_client)

    service = OrchestratorService(
        store,
        due_ids,
        process_subscriber,
        run_lock=run_lock,
    )

    nc = None
    worker = None
    try:
        nc = await nats.connect(servers=nats_url)
        js = nc.jetstream()
        await ensure_streams(js)
        worker = make_orchestrator_worker(js, service)
        await worker.start()
        logger.info(
            "Worker ready: waiting for runs (dry_run=%s auto_publish=%s)",
            dry_run,
            publish,
        )
        stop = asyncio.Event()
        scheduler_task = asyncio.create_task(
            run_daily_schedule(
                EventPublisher(js),
                stop,
                run_hour=int(os.environ.get("ORCHESTRATOR_SCHEDULE_HOUR_WAT", "8")),
            )
        )
        try:
            await worker.run_forever(stop)
        finally:
            stop.set()
            await scheduler_task
    finally:
        try:
            if worker is not None:
                await worker.stop()
        finally:
            try:
                if nc is not None:
                    await nc.drain()
            finally:
                if redis_client is not None:
                    redis_client.close()
                main_client.close()
                if report_client is not main_client:
                    report_client.close()
                if rebound_client is not main_client:
                    rebound_client.close()


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("orchestrator").setLevel(logging.INFO)
    logger.setLevel(logging.INFO)
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logger.info("Worker stopped")


if __name__ == "__main__":
    main()
