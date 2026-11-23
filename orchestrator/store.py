from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Protocol

from .models import (
    Checkpoint,
    OrchestratorRun,
    RunStatus,
    SubscriberRun,
    SubscriberRunStatus,
)


class OrchestratorStore(Protocol):
    def create_run(self, run: OrchestratorRun) -> None: ...
    def get_run(self, run_id: str) -> OrchestratorRun | None: ...
    def update_run(self, run: OrchestratorRun) -> None: ...
    def create_subscriber_run(self, row: SubscriberRun) -> None: ...
    def get_subscriber_run(self, run_id: str, subscriber_id: str) -> SubscriberRun | None: ...
    def update_subscriber_run(self, row: SubscriberRun) -> None: ...
    def list_subscriber_runs(self, run_id: str) -> list[SubscriberRun]: ...
    def save_checkpoint(self, checkpoint: Checkpoint) -> None: ...
    def is_stopped(self, switch: str) -> bool: ...


class InMemoryOrchestratorStore:
    def __init__(self) -> None:
        self.runs: dict[str, OrchestratorRun] = {}
        self.subscriber_runs: dict[tuple[str, str], SubscriberRun] = {}
        self.checkpoints: list[Checkpoint] = []
        self.stop_switches: dict[str, bool] = {}

    def create_run(self, run: OrchestratorRun) -> None:
        self.runs[run.run_id] = run.model_copy(deep=True)

    def get_run(self, run_id: str) -> OrchestratorRun | None:
        run = self.runs.get(run_id)
        return run.model_copy(deep=True) if run else None

    def update_run(self, run: OrchestratorRun) -> None:
        self.runs[run.run_id] = run.model_copy(deep=True)

    def create_subscriber_run(self, row: SubscriberRun) -> None:
        self.subscriber_runs[(row.run_id, row.subscriber_id)] = row.model_copy(deep=True)

    def get_subscriber_run(self, run_id: str, subscriber_id: str) -> SubscriberRun | None:
        row = self.subscriber_runs.get((run_id, subscriber_id))
        return row.model_copy(deep=True) if row else None

    def update_subscriber_run(self, row: SubscriberRun) -> None:
        self.subscriber_runs[(row.run_id, row.subscriber_id)] = row.model_copy(deep=True)

    def list_subscriber_runs(self, run_id: str) -> list[SubscriberRun]:
        return [
            row.model_copy(deep=True)
            for (row_run_id, _), row in self.subscriber_runs.items()
            if row_run_id == run_id
        ]

    def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        self.checkpoints.append(checkpoint.model_copy(deep=True))

    def is_stopped(self, switch: str) -> bool:
        return self.stop_switches.get(switch, False)

    def set_stopped(self, switch: str, stopped: bool) -> None:
        self.stop_switches[switch] = stopped


class PostgresOrchestratorStore:
    def __init__(self, connect):
        self._connect = connect

    def setup(self, schema_sql: str) -> None:
        """Apply an explicitly approved SQL schema from an administrator-owned path."""
        with self._connect() as conn:
            conn.execute(schema_sql)

    def create_run(self, run: OrchestratorRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO orchestrator_runs
                    (run_id, run_date, trigger, status, config_version, created_at, updated_at,
                     started_at, completed_at, due_count, skipped_count, metadata)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)
                """,
                (run.run_id, run.run_date, run.trigger, run.status.value, run.config_version,
                 run.created_at, run.updated_at, run.started_at, run.completed_at, run.due_count,
                 run.skipped_count, json.dumps(run.metadata)),
            )

    def get_run(self, run_id: str) -> OrchestratorRun | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT run_id, run_date, trigger, status, config_version, created_at, updated_at,
                       started_at, completed_at, due_count, skipped_count, metadata
                FROM orchestrator_runs WHERE run_id = %s
                """,
                (run_id,),
            ).fetchone()
        return self._run_from_row(row) if row else None

    def update_run(self, run: OrchestratorRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE orchestrator_runs
                SET status=%s, updated_at=%s, started_at=%s, completed_at=%s,
                    due_count=%s, skipped_count=%s, metadata=%s::jsonb
                WHERE run_id=%s
                """,
                (run.status.value, run.updated_at, run.started_at, run.completed_at,
                 run.due_count, run.skipped_count, json.dumps(run.metadata), run.run_id),
            )

    def create_subscriber_run(self, row: SubscriberRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO orchestrator_subscriber_runs
                    (run_id, subscriber_id, status, attempt, retryable, reason, result,
                     created_at, updated_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s)
                """,
                (row.run_id, row.subscriber_id, row.status.value, row.attempt, row.retryable,
                 row.reason, json.dumps(row.result) if row.result is not None else None,
                 row.created_at, row.updated_at),
            )

    def get_subscriber_run(self, run_id: str, subscriber_id: str) -> SubscriberRun | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT run_id, subscriber_id, status, attempt, retryable, reason, result,
                       created_at, updated_at
                FROM orchestrator_subscriber_runs
                WHERE run_id=%s AND subscriber_id=%s
                """,
                (run_id, subscriber_id),
            ).fetchone()
        return self._subscriber_from_row(row) if row else None

    def update_subscriber_run(self, row: SubscriberRun) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE orchestrator_subscriber_runs
                SET status=%s, attempt=%s, retryable=%s, reason=%s,
                    result=%s::jsonb, updated_at=%s
                WHERE run_id=%s AND subscriber_id=%s
                """,
                (row.status.value, row.attempt, row.retryable, row.reason,
                 json.dumps(row.result) if row.result is not None else None, row.updated_at,
                 row.run_id, row.subscriber_id),
            )

    def list_subscriber_runs(self, run_id: str) -> list[SubscriberRun]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, subscriber_id, status, attempt, retryable, reason, result,
                       created_at, updated_at
                FROM orchestrator_subscriber_runs
                WHERE run_id=%s
                ORDER BY subscriber_id
                """,
                (run_id,),
            ).fetchall()
        return [self._subscriber_from_row(row) for row in rows]

    def save_checkpoint(self, checkpoint: Checkpoint) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO orchestrator_checkpoints
                    (run_id, subscriber_id, stage, status, details, created_at)
                VALUES (%s,%s,%s,%s,%s::jsonb,%s)
                """,
                (checkpoint.run_id, checkpoint.subscriber_id, checkpoint.stage,
                 checkpoint.status, json.dumps(checkpoint.details), checkpoint.created_at),
            )

    def is_stopped(self, switch: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT stopped FROM orchestrator_stop_switches WHERE switch=%s",
                (switch,),
            ).fetchone()
        return bool(row and row[0])

    @staticmethod
    def _run_from_row(row: tuple[Any, ...]) -> OrchestratorRun:
        return OrchestratorRun(
            run_id=row[0], run_date=row[1], trigger=row[2], status=RunStatus(row[3]),
            config_version=row[4], created_at=row[5], updated_at=row[6],
            started_at=row[7], completed_at=row[8], due_count=row[9],
            skipped_count=row[10], metadata=row[11] or {},
        )

    @staticmethod
    def _subscriber_from_row(row: tuple[Any, ...]) -> SubscriberRun:
        return SubscriberRun(
            run_id=row[0], subscriber_id=row[1], status=SubscriberRunStatus(row[2]),
            attempt=row[3], retryable=row[4], reason=row[5], result=row[6],
            created_at=row[7], updated_at=row[8],
        )
