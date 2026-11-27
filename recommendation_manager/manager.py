"""Persist reviewed drafts and human decisions without publishing."""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from typing import Any, Callable
from uuid import uuid4

from agents.policy_reviewer.agent import ReviewedDraft
from agents.recommendation.agent import check_output, parse_facts
from audit_logs.audit_log import ActorKind, AuditEvent, AuditLog, EventType, Outcome, looks_like_identifier
from model_gateway.gateway import scan_identifiers

_TOKEN = re.compile(r"subtok_[0-9a-f]{24}")
_ACTOR = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ID = re.compile(r"[0-9a-f]{32}")
_COLUMNS = (
    "draft_id", "run_id", "cycle_date", "subscriber_token", "trigger_code",
    "reviewed", "message", "review_stale", "status", "revision", "created_at", "updated_at",
)


class RecommendationManager:
    def __init__(self, connect: Callable[[], Any], audit: AuditLog):
        self._connect = connect
        self._audit = audit

    def save_reviewed(
        self, run_id: str, cycle_date: date, subscriber_token: str, reviewed: ReviewedDraft,
    ) -> str:
        if not _TOKEN.fullmatch(subscriber_token):
            raise ValueError("Invalid subscriber token")
        if not run_id or looks_like_identifier(run_id):
            raise ValueError("Invalid run ID")
        if reviewed.mode != "shadow":
            raise ValueError("Phase 1 requires a shadow review")
        draft = reviewed.draft
        texts = [
            draft.title, draft.body,
            *(action.label for action in draft.actions),
            *(action.screen for action in draft.actions),
            *(violation.detail for violation in draft.review_reasons),
            *reviewed.review.problems,
            *(text for reason in reviewed.review.reasons for text in (reason.quote, reason.why)),
        ]
        if any(scan_identifiers(text) for text in texts):
            raise ValueError("DRAFT_OR_REVIEW_CONTAINS_IDENTIFIER")
        message = {
            "title": draft.title,
            "body": draft.body,
            "actions": [action.model_dump(mode="json") for action in draft.actions],
        }
        now = datetime.now(timezone.utc)
        draft_id = uuid4().hex
        with self._connect() as conn:
            row = conn.execute(
                """INSERT INTO recommendation_drafts
                   (draft_id, run_id, cycle_date, subscriber_token, trigger_code,
                    reviewed, message, status, created_at, updated_at)
                   VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, 'draft', %s, %s)
                   ON CONFLICT (run_id, subscriber_token, trigger_code) DO NOTHING
                   RETURNING draft_id""",
                (draft_id, run_id, cycle_date, subscriber_token, draft.trigger_code.value,
                 reviewed.model_dump_json(), json.dumps(message), now, now),
            ).fetchone()
            if row:
                conn.execute(
                    """INSERT INTO recommendation_draft_events (draft_id, action, actor, revision, occurred_at)
                       VALUES (%s, 'created', 'recommendation', 0, %s)""",
                    (draft_id, now),
                )
                return draft_id
            row = conn.execute(
                """SELECT draft_id FROM recommendation_drafts
                   WHERE run_id = %s AND subscriber_token = %s AND trigger_code = %s""",
                (run_id, subscriber_token, draft.trigger_code.value),
            ).fetchone()
            if row is None:
                raise RuntimeError("DRAFT_CONFLICT_NOT_FOUND")
            return row[0]

    def list_drafts(self, status: str = "draft", limit: int = 100) -> list[dict[str, Any]]:
        if status not in ("draft", "approved", "discarded") or not 1 <= limit <= 500:
            raise ValueError("Invalid status or limit")
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(_COLUMNS)} FROM recommendation_drafts "
                "WHERE status = %s ORDER BY created_at, draft_id LIMIT %s",
                (status, limit),
            ).fetchall()
        return [dict(zip(_COLUMNS, row)) for row in rows]

    def get(self, draft_id: str) -> dict[str, Any]:
        if not _ID.fullmatch(draft_id):
            raise ValueError("Invalid draft ID")
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {', '.join(_COLUMNS)} FROM recommendation_drafts WHERE draft_id = %s",
                (draft_id,),
            ).fetchone()
        if row is None:
            raise ValueError("Draft not found")
        return dict(zip(_COLUMNS, row))

    def decide(
        self, draft_id: str, actor: str, action: str, *,
        expected_revision: int, message: dict[str, Any] | None = None,
    ) -> None:
        if not _ID.fullmatch(draft_id) or not _ACTOR.fullmatch(actor) or looks_like_identifier(actor):
            raise ValueError("Invalid draft ID or operator code")
        if action not in ("edit", "approve", "discard") or expected_revision < 0:
            raise ValueError("Invalid action or revision")
        if (action == "edit") != (message is not None):
            raise ValueError("An edited message is required only for edit")
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            row = conn.execute(
                """SELECT run_id, subscriber_token, reviewed, status, revision
                   FROM recommendation_drafts WHERE draft_id = %s FOR UPDATE""",
                (draft_id,),
            ).fetchone()
            if row is None:
                raise ValueError("Draft not found")
            run_id, token, reviewed_data, status, revision = row
            if status != "draft" or revision != expected_revision:
                raise ValueError("Draft changed or is no longer awaiting review")
            if action == "edit":
                reviewed = ReviewedDraft.model_validate(reviewed_data)
                facts = parse_facts({
                    **reviewed.draft.trigger_facts,
                    "trigger_code": reviewed.draft.trigger_code.value,
                })
                check = check_output(json.dumps(message), facts)
                if not check.ok:
                    codes = ",".join(sorted({violation.code for violation in check.violations}))
                    raise ValueError(f"Edited message failed checks: {codes}")
            self._audit.append(AuditEvent(
                event_type=EventType.APPROVAL, outcome=Outcome.ALLOWED,
                actor=actor, actor_kind=ActorKind.HUMAN,
                action=f"draft_{action}_requested", subject=token, run_id=run_id,
                trace_id=draft_id, details={"revision": revision},
            ))
            next_status = {"edit": "draft", "approve": "approved", "discard": "discarded"}[action]
            next_revision = revision + 1
            if action == "edit":
                conn.execute(
                    """UPDATE recommendation_drafts SET message = %s::jsonb, review_stale = true,
                       revision = %s, updated_at = %s WHERE draft_id = %s""",
                    (json.dumps(message), next_revision, now, draft_id),
                )
            else:
                conn.execute(
                    """UPDATE recommendation_drafts SET status = %s, revision = %s,
                       updated_at = %s WHERE draft_id = %s""",
                    (next_status, next_revision, now, draft_id),
                )
            conn.execute(
                """INSERT INTO recommendation_draft_events (draft_id, action, actor, revision, occurred_at)
                   VALUES (%s, %s, %s, %s, %s)""",
                (draft_id, {"edit": "edited", "approve": "approved", "discard": "discarded"}[action],
                 actor, next_revision, now),
            )
