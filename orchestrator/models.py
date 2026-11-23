from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SubscriberRunStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    RETRYING = "RETRYING"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class OrchestratorRun(BaseModel):
    run_id: str
    run_date: date
    trigger: str
    status: RunStatus = RunStatus.QUEUED
    config_version: str = "v1"
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    due_count: int = 0
    skipped_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubscriberRun(BaseModel):
    run_id: str
    subscriber_id: str
    status: SubscriberRunStatus = SubscriberRunStatus.QUEUED
    attempt: int = 0
    retryable: bool = False
    reason: str | None = None
    result: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class Checkpoint(BaseModel):
    run_id: str
    subscriber_id: str
    stage: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
