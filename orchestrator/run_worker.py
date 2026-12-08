"""Run the durable recommendation Orchestrator NATS consumer."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re

import nats
from dotenv import load_dotenv
from pymongo import MongoClient

from event_bus import ensure_streams
from orchestrator.nats import (
    ORCHESTRATOR_EXISTING_DURABLE, ORCHESTRATOR_EXISTING_SUBJECT,
    ORCHESTRATOR_TEST_DURABLE, ORCHESTRATOR_TEST_SUBJECT, make_agent_test_worker,
    make_orchestrator_worker,
)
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


def _gateway_test_subscribers(dry_run: bool, publish: bool) -> set[str] | None:
    backend = os.environ.get("ORCHESTRATOR_MODEL_BACKEND", "legacy")
    if backend == "legacy":
        return None
    if backend not in ("local-gateway", "local-gateway-existing"):
        raise ValueError("ORCHESTRATOR_MODEL_BACKEND must be legacy, local-gateway or local-gateway-existing.")
    if not dry_run or publish:
        raise ValueError("local-gateway requires ORCHESTRATOR_DRY_RUN=1 and ORCHESTRATOR_AUTO_PUBLISH=0.")
    if backend == "local-gateway-existing":
        if os.environ.get("ORCHESTRATOR_UNPROTECTED_DATA_TEST") != "1":
            raise ValueError("Existing-data testing requires ORCHESTRATOR_UNPROTECTED_DATA_TEST=1.")
        if os.environ.get("ORCHESTRATOR_USE_VAULT") != "1":
            raise ValueError("Existing-data testing requires ORCHESTRATOR_USE_VAULT=1.")
        ids = {value.strip() for value in _required_env("ORCHESTRATOR_TEST_SUBSCRIBER_IDS").split(",") if value.strip()}
        if not ids:
            raise ValueError("ORCHESTRATOR_TEST_SUBSCRIBER_IDS must contain at least one subscriber ID.")
        _required_env("LLAMA_API_KEY")
        return ids
    if os.environ.get("ORCHESTRATOR_SYNTHETIC_DATA") != "1":
        raise ValueError("local-gateway requires confirmation that all source data is synthetic.")
    if os.environ.get("ORCHESTRATOR_USE_VAULT") == "1":
        raise ValueError("local-gateway test mode does not support vault access.")
    ids = {value.strip() for value in _required_env("ORCHESTRATOR_TEST_SUBSCRIBER_IDS").split(",") if value.strip()}
    if not ids:
        raise ValueError("ORCHESTRATOR_TEST_SUBSCRIBER_IDS must contain at least one subscriber ID.")
    _required_env("LLAMA_API_KEY")
    _required_env("ORCHESTRATOR_TEST_NATS_URL")
    _required_env("ORCHESTRATOR_TEST_DATABASE_URL")
    _required_env("ORCHESTRATOR_TEST_SNAPSHOTS_COLLECTION")
    _required_env("ORCHESTRATOR_TEST_DECISION_COLLECTION")
    return ids


def _local_gateway_runtime(sink=None, *, measure_cpu: bool = False, allow_synthetic_gemini: bool = False):
    from local_inference.client import LocalLLMClient
    from model_gateway.gateway import GatewayConfig, MemorySink, ModelGateway

    local_key = _required_env("LLAMA_API_KEY")
    requested_gemini = os.environ.get("ORCHESTRATOR_SYNTHETIC_GEMINI") == "1"
    enable_gemini = (
        allow_synthetic_gemini
        and os.environ.get("ORCHESTRATOR_SYNTHETIC_DATA") == "1"
        and os.environ.get("ORCHESTRATOR_MODEL_BACKEND") == "local-gateway"
        and requested_gemini
    )
    external = None
    external_model = None
    if enable_gemini:
        from agents.recommendation.agent import GeminiClient

        external_model = _required_env("GEMINI_MODEL").strip()
        key = _required_env("GEMINI_API_KEY").strip()
        if not external_model or not key:
            raise ValueError("GEMINI_MODEL and GEMINI_API_KEY must not be blank.")
        external = GeminiClient(model=external_model, api_key=key)
        logger.warning("Gemini fallback enabled for synthetic test data only; external calls may incur charges.")
    elif requested_gemini:
        logger.warning("Synthetic Gemini fallback ignored outside the synthetic local-gateway mode.")
    config = GatewayConfig(
        local_url="http://127.0.0.1:8080",
        local_model=os.environ.get("ORCHESTRATOR_LOCAL_MODEL", "granite-4.2-3b-Q4_K_M"),
        external_model=external_model,
    )
    local = LocalLLMClient(config.local_url, model=config.local_model, api_key=local_key, direct=True)
    try:
        local.check_ready()
    except (ConnectionError, RuntimeError, TimeoutError, OSError):
        raise RuntimeError("The local model server is unavailable or rejected LLAMA_API_KEY.") from None

    cpu_meter = None
    if measure_cpu or os.environ.get("ORCHESTRATOR_MODEL_BACKEND") == "local-gateway-existing":
        from model_gateway.cpu_meter import ProcessCpuMeter
        import psutil
        try:
            meter = ProcessCpuMeter(int(_required_env("ORCHESTRATOR_LLAMA_PID")))
        except (ValueError, psutil.Error, RuntimeError) as exc:
            raise RuntimeError("ORCHESTRATOR_LLAMA_PID must identify an accessible llama-server process.") from exc
        cpu_meter = meter.read
    return ModelGateway(local, external=external, sink=sink or MemorySink(), config=config, cpu_meter=cpu_meter)


def _local_gateway_writer(sink=None, gateway=None):
    from agents.policy_reviewer.agent import REVIEWER_PROMPT_VERSION, ReviewedDraft
    from agents.recommendation.agent import PROMPT_VERSION
    from orchestrator.recommendation import GatewayRecommendationWriter

    gateway = gateway or _local_gateway_runtime(sink, allow_synthetic_gemini=True)

    def show_draft(result: ReviewedDraft) -> None:
        print(json.dumps({
            "draft": result.draft.model_dump(mode="json"),
            "review_verdict": result.review.verdict.value,
        }), flush=True)

    show_preview = (
        os.environ.get("ORCHESTRATOR_SHOW_EXISTING_DRAFT") == "1"
        if os.environ.get("ORCHESTRATOR_MODEL_BACKEND") == "local-gateway-existing"
        else os.environ.get("ORCHESTRATOR_SHOW_SYNTHETIC_DRAFT") == "1"
    )
    return GatewayRecommendationWriter(
        gateway.client("recommendation", PROMPT_VERSION),
        gateway.client("reviewer", REVIEWER_PROMPT_VERSION),
        on_result=show_draft if show_preview else None,
    )


def _existing_subscriber_tokens(db, names, ids: set[str]) -> dict[str, str]:
    from vault.mongo_store import MongoVaultStore

    vault_store = MongoVaultStore(db[names.vault_tokens])
    tokens: dict[str, str] = {}
    for subscriber_id in ids:
        rows = list(db[names.subscribers].find(
            {"subscriber_id": subscriber_id}, {"pii_token": 1, "_id": 0}
        ).limit(2))
        token = rows[0].get("pii_token") if len(rows) == 1 else None
        if not isinstance(token, str) or re.fullmatch(r"subtok_[0-9a-f]{24}", token) is None:
            raise ValueError("Each selected subscriber must have one valid vault token.")
        entry = vault_store.get_token(token)
        if entry is None or entry.erased_at is not None:
            raise ValueError("Each selected subscriber must have an active vault record.")
        if token in tokens.values():
            raise ValueError("Selected subscribers must have distinct vault tokens.")
        tokens[subscriber_id] = token
    return tokens


async def serve() -> None:
    logger.info("Worker starting")
    dry_run = os.environ.get("ORCHESTRATOR_DRY_RUN", "1") == "1"
    publish = os.environ.get("ORCHESTRATOR_AUTO_PUBLISH", "0") == "1"
    test_subscribers = _gateway_test_subscribers(dry_run, publish)
    existing_mode = os.environ.get("ORCHESTRATOR_MODEL_BACKEND") == "local-gateway-existing"
    save_drafts = os.environ.get("ORCHESTRATOR_SAVE_DRAFTS") == "1"
    if save_drafts and (not existing_mode or not dry_run or publish):
        raise ValueError("ORCHESTRATOR_SAVE_DRAFTS requires existing-data gateway dry-run mode.")
    if test_subscribers is None or existing_mode:
        nats_url = _required_env("NATS_URL")
        orchestrator_dsn = _required_env("ORCHESTRATOR_DATABASE_URL")
    else:
        nats_url = _required_env("ORCHESTRATOR_TEST_NATS_URL")
        orchestrator_dsn = _required_env("ORCHESTRATOR_TEST_DATABASE_URL")
        if nats_url == os.environ.get("NATS_URL") or orchestrator_dsn == os.environ.get("ORCHESTRATOR_DATABASE_URL"):
            raise ValueError("Gateway tests require separate NATS and orchestrator databases.")
    mongo_uri = _required_env("MONGO_URI")
    mongo_db_name = _required_env("MONGO_DB")

    import psycopg
    import runner

    observability = None
    usage_store = None
    audit = None
    if existing_mode:
        from cost_tracker.model_usage import PostgresModelUsage
        from orchestrator.observability import WorkflowObservability
        usage_store = PostgresModelUsage(lambda: psycopg.connect(orchestrator_dsn))
        audit = runner.build_audit_log()
        observability = WorkflowObservability(
            audit,
            usage_store,
        )
        logger.warning("Workflow audit and model metering are best-effort in this development test.")
    test_writer = _local_gateway_writer(observability) if test_subscribers is not None else None
    enable_agent_tests = os.environ.get("ORCHESTRATOR_AGENT_PLAYBOOK_TESTS") == "1"
    if enable_agent_tests and (
        test_subscribers is None or existing_mode
    ):
        raise ValueError(
            "Agent playbook tests require the synthetic local-gateway mode."
        )
    agent_dispatcher = None
    agent_observability = None
    if enable_agent_tests:
        from orchestrator.agent_workflow import AgentWorkflowDispatcher

        if os.environ.get("ORCHESTRATOR_AGENT_COST_TRACKING") == "1":
            from cost_tracker.model_usage import PostgresModelUsage
            from orchestrator.observability import WorkflowObservability

            usage_store = PostgresModelUsage(lambda: psycopg.connect(orchestrator_dsn))
            agent_observability = WorkflowObservability(None, usage_store)
            logger.warning("Synthetic agent model metering is best-effort; costs are estimates.")
        agent_gateway = _local_gateway_runtime(
            agent_observability, measure_cpu=agent_observability is not None, allow_synthetic_gemini=True
        )
        agent_dispatcher = AgentWorkflowDispatcher(agent_gateway.client)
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
    if test_subscribers is not None and not existing_mode:
        test_snapshots = _required_env("ORCHESTRATOR_TEST_SNAPSHOTS_COLLECTION")
        test_decisions = _required_env("ORCHESTRATOR_TEST_DECISION_COLLECTION")
        if test_snapshots in (names.snapshots, names.decision_log) or test_decisions in (names.snapshots, names.decision_log):
            raise ValueError("Gateway test output collections must differ from regular output collections.")
        names = names.model_copy(update={"snapshots": test_snapshots, "decision_log": test_decisions})
    names.check_outputs_are_separate_from_inputs()
    tokens = _existing_subscriber_tokens(main_db, names, test_subscribers) if existing_mode and test_subscribers else {}
    subscriber_for_token = {token: subscriber for subscriber, token in tokens.items()}
    llm: runner.LLMClient = runner.FakeLLM()
    if test_subscribers is None and os.environ.get("GEMINI_MODEL"):
        llm = runner.GeminiClient(model=_required_env("GEMINI_MODEL"))
    deps = runner.build_mongo_deps(
        main_db,
        report_db,
        rebound_db,
        names,
        llm,
        only=test_subscribers,
        use_vault=os.environ.get("ORCHESTRATOR_USE_VAULT") == "1",
    )
    if test_writer is not None:
        deps.recommendation_writer = test_writer
    if existing_mode:
        from orchestrator.decision_log import PostgresDecisionLog
        with psycopg.connect(orchestrator_dsn) as conn:
            if conn.execute("SELECT to_regclass('orchestrator_decision_log')").fetchone()[0] is None:
                raise RuntimeError("Apply orchestrator/schema.sql before starting existing-data testing.")
        deps.decision_log = PostgresDecisionLog(lambda: psycopg.connect(orchestrator_dsn), tokens)
        if save_drafts:
            from recommendation_manager import RecommendationManager
            if audit is None:
                raise RuntimeError("Draft manager requires an audit log.")
            with psycopg.connect(orchestrator_dsn) as conn:
                row = conn.execute(
                    "SELECT to_regclass('recommendation_drafts'), to_regclass('recommendation_draft_events')"
                ).fetchone()
                if not row or not all(row):
                    raise RuntimeError("Apply recommendation_manager/schema.sql before saving drafts.")
            manager = RecommendationManager(lambda: psycopg.connect(orchestrator_dsn), audit)

            def save_draft(record, cycle_date, reviewed):
                token = tokens.get(record.subscriber_id)
                if token is None:
                    raise ValueError("DRAFT_SUBSCRIBER_TOKEN_UNAVAILABLE")
                try:
                    manager.save_reviewed(record.run_id, cycle_date, token, reviewed)
                except psycopg.Error:
                    raise runner.DraftStorageUnavailable("DRAFT_STORE_UNAVAILABLE") from None

            deps.draft_store = save_draft
        logger.warning(
            "Existing-data test: consent, policy, budget and encrypted snapshot controls are not enforced."
        )

    store = PostgresOrchestratorStore(lambda: psycopg.connect(orchestrator_dsn))
    state = runner.RunState()
    now = None

    def process_subscriber(subscriber_id: str, run_date, run_id: str) -> dict:
        source_id = subscriber_for_token[subscriber_id] if existing_mode else subscriber_id
        def process():
            return runner.process_and_log_subscriber(
                source_id,
                run_date,
                run_id,
                deps,
                runner.RunnerConfig(dry_run=dry_run, auto_publish=publish, save_gateway_drafts=save_drafts),
                state,
                now or __import__("datetime").datetime.now(runner.timezone.utc),
            ).model_dump(mode="json")
        if observability is not None:
            rows = [
                row for row in deps.subscribers.find_candidates()
                if row.get("subscriber_id") == source_id
            ]
            if len(rows) != 1 or not isinstance(rows[0].get("plan"), str) or not rows[0]["plan"].strip():
                raise ValueError("Selected subscriber must have one valid plan for cost attribution.")
            with observability.subscriber(run_id, subscriber_id, rows[0]["plan"]):
                result = process()
        else:
            result = process()
        if existing_mode:
            result["subscriber_id"] = subscriber_id
        return result

    from orchestrator.service import OrchestratorService
    from subscriber import select_subscribers

    selections = {}

    def due_ids(run_date):
        selection = select_subscribers(
            run_date,
            deps.subscribers,
            deps.step1_cfg,
        )
        selections[run_date] = selection
        return [tokens[subscriber_id] for subscriber_id in selection.due] if existing_mode else selection.due

    def log_step1_skips(run_date, run_id: str) -> None:
        selection = selections.pop(run_date, None)
        if selection is None:
            return
        for skipped in selection.skipped:
            runner.write_decision_log(
                deps,
                runner.DecisionRow(
                    run_id=run_id,
                    subscriber_id=skipped.subscriber_id or "UNKNOWN",
                    run_date=run_date.isoformat(),
                    outcome=runner.Outcome.SKIPPED,
                    reasons=[skipped.reason],
                ),
            )

    run_lock = None
    redis_client = None
    if test_subscribers is None and os.environ.get("REDIS_HOST") and os.environ.get("REDIS_PASSWORD"):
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
    workers = []
    try:
        nc = await nats.connect(servers=nats_url)
        js = nc.jetstream()
        if existing_mode:
            await js.stream_info("CCQ_EVENTS")
        else:
            await ensure_streams(js)
        if existing_mode:
            worker = make_orchestrator_worker(
                js, service, on_run_created=log_step1_skips,
                on_run_finished=observability.run_finished if observability is not None else None,
                offload_run=True,
                durable=ORCHESTRATOR_EXISTING_DURABLE, subject=ORCHESTRATOR_EXISTING_SUBJECT,
            )
        elif test_subscribers is None:
            worker = make_orchestrator_worker(js, service, on_run_created=log_step1_skips)
        else:
            worker = make_orchestrator_worker(
                js, service, on_run_created=log_step1_skips,
                durable=ORCHESTRATOR_TEST_DURABLE, subject=ORCHESTRATOR_TEST_SUBJECT,
            )
        workers.append(worker)
        if agent_dispatcher is not None:
            workers.append(make_agent_test_worker(
                js, store, agent_dispatcher, observability=agent_observability,
            ))
        for active_worker in workers:
            await active_worker.start()
        logger.info(
            "Worker ready: waiting for runs (dry_run=%s auto_publish=%s backend=%s agent_playbooks=%s)",
            dry_run,
            publish,
            "local-gateway-existing" if existing_mode else "local-gateway" if test_subscribers is not None else "legacy",
            agent_dispatcher is not None,
        )
        stop = asyncio.Event()
        scheduler_task = None
        outbox_task = None
        if usage_store is not None:
            from cost_tracker.model_usage import deliver_outbox
            outbox_task = asyncio.create_task(deliver_outbox(usage_store, EventPublisher(js), stop))
        if test_subscribers is None:
            scheduler_task = asyncio.create_task(
                run_daily_schedule(
                    EventPublisher(js),
                    stop,
                    run_hour=int(os.environ.get("ORCHESTRATOR_SCHEDULE_HOUR_WAT", "8")),
                )
            )
        try:
            if len(workers) == 1:
                await workers[0].run_forever(stop)
            else:
                await asyncio.gather(
                    *(active_worker.run_forever(stop) for active_worker in workers)
                )
        finally:
            stop.set()
            if scheduler_task is not None:
                await scheduler_task
            if outbox_task is not None:
                await outbox_task
    finally:
        try:
            for active_worker in reversed(workers):
                await active_worker.stop()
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
