import copy
import json
from datetime import date

import pytest
import psycopg

from agents.policy_reviewer.agent import Review, ReviewReason, Verdict, combine
from agents.recommendation.agent import GOLDEN, Recommender, ScriptedLLM
from audit_logs.audit_log import AuditLog, AuditQuery, AuditUnavailable, InMemoryAuditStore
from .manager import RecommendationManager, _COLUMNS

TOKEN = "subtok_" + "ab12" * 6


class Cursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class Database:
    def __init__(self):
        self.drafts = {}
        self.events = []
        self.fail_decision_event = False

    def __call__(self):
        return Connection(self)


class Connection:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        self.snapshot = copy.deepcopy((self.db.drafts, self.db.events))
        return self

    def __exit__(self, kind, value, traceback):
        if kind:
            self.db.drafts, self.db.events = self.snapshot

    def execute(self, query, values):
        db = self.db
        if "INSERT INTO recommendation_drafts" in query:
            draft_id, run_id, day, token, trigger, reviewed, message, created, updated = values
            existing = next((row for row in db.drafts.values() if
                             (row["run_id"], row["subscriber_token"], row["trigger_code"]) ==
                             (run_id, token, trigger)), None)
            if existing:
                return Cursor([])
            db.drafts[draft_id] = dict(zip(_COLUMNS, (
                draft_id, run_id, day, token, trigger, json.loads(reviewed), json.loads(message),
                False, "draft", 0, created, updated,
            )))
            return Cursor([(draft_id,)])
        if "INSERT INTO recommendation_draft_events" in query:
            if db.fail_decision_event and len(values) == 5:
                raise psycopg.OperationalError("database unavailable")
            db.events.append(values)
            return Cursor([])
        if "SELECT draft_id FROM recommendation_drafts" in query:
            rows = [(row["draft_id"],) for row in db.drafts.values() if
                    (row["run_id"], row["subscriber_token"], row["trigger_code"]) == values]
            return Cursor(rows)
        if "FOR UPDATE" in query:
            row = db.drafts.get(values[0])
            return Cursor([tuple(row[key] for key in ("run_id", "subscriber_token", "reviewed", "status", "revision"))] if row else [])
        if "UPDATE recommendation_drafts SET message" in query:
            message, revision, updated, draft_id = values
            db.drafts[draft_id].update(message=json.loads(message), review_stale=True, revision=revision, updated_at=updated)
            return Cursor([])
        if "UPDATE recommendation_drafts SET status" in query:
            status, revision, updated, draft_id = values
            db.drafts[draft_id].update(status=status, revision=revision, updated_at=updated)
            return Cursor([])
        if "WHERE status = %s" in query:
            status, limit = values
            rows = [tuple(row[key] for key in _COLUMNS) for row in db.drafts.values() if row["status"] == status]
            return Cursor(rows[:limit])
        if "WHERE draft_id = %s" in query:
            row = db.drafts.get(values[0])
            return Cursor([tuple(row[key] for key in _COLUMNS)] if row else [])
        raise AssertionError("Unexpected SQL")


@pytest.fixture
def manager():
    db = Database()
    audit = AuditLog(InMemoryAuditStore())
    return RecommendationManager(db, audit), db, audit


def reviewed():
    _, facts, text = next(case for case in GOLDEN if case[1]["trigger_code"] == "LOW_SCORE")
    draft = Recommender(ScriptedLLM([text])).write(facts)
    return combine(draft, Review(verdict=Verdict.REJECT), mode="shadow")


def test_draft_persists_shadow_review_and_duplicate_run_is_idempotent(manager):
    service, db, audit = manager
    result = reviewed()
    draft_id = service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, result)
    assert service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, result) == draft_id
    next_id = service.save_reviewed("run-2", date(2026, 12, 20), TOKEN, result)
    assert next_id != draft_id
    row = service.get(draft_id)
    assert row["status"] == "draft"
    assert row["reviewed"]["review"]["verdict"] == "reject"
    assert row["reviewed"]["mode"] == "shadow"
    assert len(db.events) == 2
    assert len(service.list_drafts()) == 2
    assert not audit.query()


def test_human_approval_is_local_only_and_conflicts_are_rejected(manager):
    service, db, audit = manager
    draft_id = service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, reviewed())
    service.decide(draft_id, "admin_test", "approve", expected_revision=0)
    row = service.get(draft_id)
    assert row["status"] == "approved" and row["revision"] == 1
    assert len(db.events) == 2
    assert audit.query(AuditQuery(run_id="run-1"))[0].action == "draft_approve_requested"
    with pytest.raises(ValueError, match="no longer awaiting"):
        service.decide(draft_id, "admin_test", "approve", expected_revision=0)
    assert len(db.events) == 2


def test_edit_validates_content_and_marks_original_shadow_review_stale(manager):
    service, _, _ = manager
    draft_id = service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, reviewed())
    message = service.get(draft_id)["message"].copy()
    message["title"] = "Credit score update"
    service.decide(draft_id, "admin_test", "edit", expected_revision=0, message=message)
    row = service.get(draft_id)
    assert row["message"]["title"] == "Credit score update"
    assert row["review_stale"] is True
    assert row["reviewed"]["draft"]["title"] != row["message"]["title"]
    with pytest.raises(ValueError, match="changed"):
        service.decide(draft_id, "admin_test", "discard", expected_revision=0)
    message["body"] = "Your score is guaranteed to reach 999."
    with pytest.raises(ValueError, match="failed checks"):
        service.decide(draft_id, "admin_test", "edit", expected_revision=1, message=message)
    service.decide(draft_id, "admin_test", "discard", expected_revision=1)
    assert service.get(draft_id)["status"] == "discarded"


def test_failed_audit_prevents_admin_decision(manager):
    service, db, _ = manager
    draft_id = service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, reviewed())

    class BrokenAudit(InMemoryAuditStore):
        def append(self, build):
            raise RuntimeError("down")

    service = RecommendationManager(db, AuditLog(BrokenAudit()))
    with pytest.raises(AuditUnavailable):
        service.decide(draft_id, "admin_test", "approve", expected_revision=0)
    assert service.get(draft_id)["status"] == "draft"
    assert len(db.events) == 1


def test_failed_decision_commit_keeps_only_an_audit_request(manager):
    service, db, audit = manager
    draft_id = service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, reviewed())
    db.fail_decision_event = True
    with pytest.raises(psycopg.OperationalError):
        service.decide(draft_id, "admin_test", "approve", expected_revision=0)
    assert service.get(draft_id)["status"] == "draft"
    assert len(db.events) == 1
    assert audit.query()[0].action == "draft_approve_requested"


def test_real_identifiers_are_rejected(manager):
    service, _, _ = manager
    with pytest.raises(ValueError, match="token"):
        service.save_reviewed("run-1", date(2026, 11, 20), "08031234567", reviewed())
    draft_id = service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, reviewed())
    with pytest.raises(ValueError, match="operator"):
        service.decide(draft_id, "08031234567", "approve", expected_revision=0)


def test_identifiers_in_reviewer_reason_are_not_saved(manager):
    service, db, _ = manager
    result = reviewed()
    result.review.reasons = [ReviewReason(code="OTHER", why="Contact 08031234567")]
    with pytest.raises(ValueError, match="CONTAINS_IDENTIFIER"):
        service.save_reviewed("run-1", date(2026, 11, 20), TOKEN, result)
    assert not db.drafts
