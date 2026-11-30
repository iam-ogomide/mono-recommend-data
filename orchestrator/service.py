from __future__ import annotations

from datetime import date, datetime, timezone
import logging
from typing import Any, Callable, Protocol
from uuid import uuid4

from .models import (
    Checkpoint,
    OrchestratorRun,
    RunStatus,
    SubscriberRun,
    SubscriberRunStatus,
)
from .store import OrchestratorStore


SubscriberProcessor = Callable[[str, date, str], dict[str, Any]]
logger = logging.getLogger(__name__)


class RunLock(Protocol):
    def acquire(self, run_id: str, subscriber_id: str) -> bool: ...
    def release(self, run_id: str, subscriber_id: str) -> None: ...


class OrchestratorService:
    """Small durable orchestration layer around the existing recommendation pipeline."""

    def __init__(
        self,
        store: OrchestratorStore,
        subscriber_ids: list[str] | Callable[[date], list[str]],
        process_subscriber: SubscriberProcessor,
        *,
        max_attempts: int = 3,
        run_lock: RunLock | None = None,
        agent_stop_switch: str | None = "recommendation_agent_stopped",
        check_daily_runs_stopped: bool = True,
    ) -> None:
        self.store = store
        self.subscriber_ids = subscriber_ids
        self.process_subscriber = process_subscriber
        self.max_attempts = max_attempts
        self.run_lock = run_lock
        self.agent_stop_switch = agent_stop_switch
        self.check_daily_runs_stopped = check_daily_runs_stopped

    def start_run(
        self,
        run_date: date,
        *,
        trigger: str = "daily",
        run_id: str | None = None,
        due_subscriber_ids: list[str] | None = None,
    ) -> OrchestratorRun:
        if self.check_daily_runs_stopped and self.store.is_stopped("daily_runs_stopped"):
            raise RuntimeError("DAILY_RUNS_STOPPED")
        if self.store.is_stopped("all_agents_stopped"):
            raise RuntimeError("ALL_AGENTS_STOPPED")

        now = datetime.now(timezone.utc)
        run_id = run_id or f"run-{run_date.isoformat()}-{uuid4().hex[:8]}"

        existing = self.store.get_run(run_id)
        if existing is not None:
            return existing

        if due_subscriber_ids is not None:
            subscriber_ids = due_subscriber_ids
        elif callable(self.subscriber_ids):
            subscriber_ids = self.subscriber_ids(run_date)
        else:
            subscriber_ids = list(self.subscriber_ids)

        run = OrchestratorRun(
            run_id=run_id,
            run_date=run_date,
            trigger=trigger,
            status=RunStatus.QUEUED,
            created_at=now,
            updated_at=now,
            due_count=len(subscriber_ids),
        )
        self.store.create_run(run)

        for subscriber_id in subscriber_ids:
            row = SubscriberRun(
                run_id=run_id,
                subscriber_id=subscriber_id,
                status=SubscriberRunStatus.QUEUED,
                created_at=now,
                updated_at=now,
            )
            self.store.create_subscriber_run(row)

        return run

    def checkpoint(
        self,
        run_id: str,
        subscriber_id: str,
        stage: str,
        status: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.store.save_checkpoint(
            Checkpoint(
                run_id=run_id,
                subscriber_id=subscriber_id,
                stage=stage,
                status=status,
                details=details or {},
                created_at=datetime.now(timezone.utc),
            )
        )

    def pause(self, run_id: str) -> OrchestratorRun:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        run.status = RunStatus.PAUSED
        run.updated_at = datetime.now(timezone.utc)
        self.store.update_run(run)
        return run

    def cancel(self, run_id: str) -> OrchestratorRun:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        run.status = RunStatus.CANCELLED
        run.completed_at = datetime.now(timezone.utc)
        run.updated_at = run.completed_at
        self.store.update_run(run)
        for row in self.store.list_subscriber_runs(run_id):
            if row.status not in (
                SubscriberRunStatus.COMPLETED,
                SubscriberRunStatus.SKIPPED,
            ):
                row.status = SubscriberRunStatus.CANCELLED
                row.updated_at = run.updated_at
                self.store.update_subscriber_run(row)
        return run

    def run(self, run_id: str) -> OrchestratorRun:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if run.status in (RunStatus.PAUSED, RunStatus.CANCELLED, RunStatus.COMPLETED):
            return run

        if self.store.is_stopped("all_agents_stopped"):
            return self._fail_run(run, "ALL_AGENTS_STOPPED")
        if self.agent_stop_switch and self.store.is_stopped(self.agent_stop_switch):
            reason = (
                "RECOMMENDATION_AGENT_STOPPED"
                if self.agent_stop_switch == "recommendation_agent_stopped"
                else f"{self.agent_stop_switch.upper()}_STOPPED"
            )
            return self._fail_run(run, reason)

        now = datetime.now(timezone.utc)
        run.status = RunStatus.RUNNING
        run.started_at = run.started_at or now
        run.updated_at = now
        self.store.update_run(run)

        for row in self.store.list_subscriber_runs(run_id):
            if row.status in (
                SubscriberRunStatus.COMPLETED,
                SubscriberRunStatus.SKIPPED,
                SubscriberRunStatus.CANCELLED,
            ):
                continue

            run = self.store.get_run(run_id)
            if run is None or run.status == RunStatus.PAUSED:
                break
            if run.status == RunStatus.CANCELLED:
                break

            self._process_subscriber(run, row)

        current = self.store.get_run(run_id)
        if current is None:
            return run
        if current.status in (RunStatus.PAUSED, RunStatus.CANCELLED):
            return current

        subscriber_rows = self.store.list_subscriber_runs(run_id)
        failed = any(row.status == SubscriberRunStatus.FAILED for row in subscriber_rows)
        current.status = RunStatus.FAILED if failed else RunStatus.COMPLETED
        current.completed_at = datetime.now(timezone.utc)
        current.updated_at = current.completed_at
        current.skipped_count = sum(
            1 for row in subscriber_rows
            if row.status in (SubscriberRunStatus.SKIPPED, SubscriberRunStatus.FAILED)
        )
        self.store.update_run(current)
        return current

    def retry(self, run_id: str) -> OrchestratorRun:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)

        for row in self.store.list_subscriber_runs(run_id):
            if row.status != SubscriberRunStatus.FAILED or not row.retryable:
                continue
            if row.attempt >= self.max_attempts:
                continue
            row.status = SubscriberRunStatus.RETRYING
            row.updated_at = datetime.now(timezone.utc)
            self.store.update_subscriber_run(row)

        run.status = RunStatus.QUEUED
        run.updated_at = datetime.now(timezone.utc)
        run.completed_at = None
        self.store.update_run(run)
        return self.run(run_id)

    def reconcile(self, run_id: str) -> OrchestratorRun:
        """Recover subscriber work interrupted before completion, such as a worker restart."""
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)

        for row in self.store.list_subscriber_runs(run_id):
            if row.status == SubscriberRunStatus.RUNNING:
                if row.attempt < self.max_attempts:
                    row.status = SubscriberRunStatus.RETRYING
                    row.retryable = True
                    row.reason = "WORKER_RESTART"
                else:
                    row.status = SubscriberRunStatus.FAILED
                    row.retryable = False
                    row.reason = "MAX_ATTEMPTS"
                row.updated_at = datetime.now(timezone.utc)
                self.store.update_subscriber_run(row)

        if run.status == RunStatus.RUNNING:
            run.status = RunStatus.QUEUED
            run.updated_at = datetime.now(timezone.utc)
            run.completed_at = None
            self.store.update_run(run)
        return self.run(run_id)

    def _process_subscriber(self, run: OrchestratorRun, row: SubscriberRun) -> None:
        if self.run_lock is not None:
            if not self.run_lock.acquire(run.run_id, row.subscriber_id):
                return

        row.status = SubscriberRunStatus.RUNNING
        row.attempt += 1
        row.updated_at = datetime.now(timezone.utc)
        self.store.update_subscriber_run(row)
        self.checkpoint(run.run_id, row.subscriber_id, "subscriber", "started")
        logger.info("Subscriber processing started: attempt=%s", row.attempt)

        try:
            result = self.process_subscriber(
                row.subscriber_id,
                run.run_date,
                run.run_id,
            )
            outcome = str(result.get("outcome", ""))
            if outcome == "ERROR":
                row.status = SubscriberRunStatus.FAILED
                row.reason = ";".join(result.get("reasons", [])) or "UNEXPECTED_ERROR"
                row.retryable = bool(result.get("retryable", False))
            elif outcome in ("SKIPPED", "SUPPRESSED", "NO_TRIGGER"):
                row.status = SubscriberRunStatus.SKIPPED
            else:
                row.status = SubscriberRunStatus.COMPLETED
            row.result = result
            if outcome != "ERROR":
                row.reason = None
                row.retryable = False
            row.updated_at = datetime.now(timezone.utc)
            self.store.update_subscriber_run(row)
            self.checkpoint(
                run.run_id,
                row.subscriber_id,
                "subscriber",
                "completed",
                result,
            )
            if outcome == "ERROR":
                logger.error("Subscriber processing finished with outcome=ERROR")
            else:
                logger.info("Subscriber processing finished: status=%s", row.status.value)
        except Exception as exc:
            retryable = getattr(exc, "retryable", False)
            row.status = SubscriberRunStatus.FAILED
            row.reason = f"{type(exc).__name__}:{getattr(exc, 'reason', '')}".rstrip(":")
            row.retryable = retryable
            row.updated_at = datetime.now(timezone.utc)
            self.store.update_subscriber_run(row)
            self.checkpoint(
                run.run_id,
                row.subscriber_id,
                "subscriber",
                "failed",
                {"reason": row.reason},
            )
            logger.error("Subscriber processing failed: error=%s", type(exc).__name__)
        finally:
            if self.run_lock is not None:
                self.run_lock.release(run.run_id, row.subscriber_id)

    def _fail_run(self, run: OrchestratorRun, reason: str) -> OrchestratorRun:
        run.status = RunStatus.FAILED
        run.completed_at = datetime.now(timezone.utc)
        run.updated_at = run.completed_at
        run.metadata = {**run.metadata, "reason": reason}
        self.store.update_run(run)
        return run
