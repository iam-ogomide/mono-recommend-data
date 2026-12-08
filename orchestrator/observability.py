"""Development-only workflow audit and unpriced model metering."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Generator

import psycopg
from event_bus import IdentifierInEvent

from audit_logs.audit_log import ActorKind, AuditEvent, AuditLog, AuditUnavailable, EventType, Outcome
from cost_tracker.model_usage import PostgresModelUsage

logger = logging.getLogger(__name__)


class WorkflowObservability:
    def __init__(self, audit: AuditLog | None, usage: PostgresModelUsage):
        self._audit = audit
        self._usage = usage
        self._context: ContextVar[tuple[str, str, str] | None] = ContextVar("workflow_context", default=None)

    @contextmanager
    def subscriber(self, run_id: str, token: str, plan: str) -> Generator[None, None, None]:
        marker = self._context.set((run_id, token, plan))
        try:
            yield
        finally:
            self._context.reset(marker)

    def _append(self, event: AuditEvent) -> None:
        if self._audit is None:
            return
        try:
            self._audit.append(event)
        except AuditUnavailable:
            logger.warning("Workflow audit record missing: action=%s run_id=%s", event.action, event.run_id)

    def emit(self, event: dict) -> None:
        context = self._context.get()
        if context is None:
            logger.warning("Model usage and audit records missing: no subscriber context")
            return
        run_id, token, plan = context
        route = event.get("route")
        # A last-resort event describes an already recorded provider response.
        if str(event.get("reason", "")).startswith("last_resort:"):
            return
        if route in ("local", "external"):
            try:
                self._usage.record(event, run_id, token, plan)
            except (psycopg.Error, IdentifierInEvent, ValueError, TypeError, KeyError) as exc:
                logger.warning("Model usage record missing: run_id=%s error=%s", run_id, type(exc).__name__)
        self._append(AuditEvent(
            event_type=EventType.TOOL_CALL,
            outcome=Outcome.DENIED if route == "blocked" else Outcome.ALLOWED if event.get("ok") else Outcome.ERROR,
            actor=event.get("agent", "model_gateway"),
            actor_kind=ActorKind.AGENT,
            action="model_gateway",
            subject=token,
            run_id=run_id,
            trace_id=event.get("event_id"),
            details={"route": route, "model": event.get("model_version"), "reason": event.get("reason")},
        ))

    def run_finished(self, run_id: str, status: str) -> None:
        self._append(AuditEvent(
            event_type=EventType.TOOL_CALL,
            outcome=Outcome.ALLOWED if status == "COMPLETED" else Outcome.ERROR,
            actor="orchestrator",
            action="run_finished",
            run_id=run_id,
            details={"status": status},
        ))
