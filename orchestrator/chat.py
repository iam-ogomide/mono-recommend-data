"""Synthetic Concierge chat with durable orchestration and encrypted history."""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
from contextlib import nullcontext
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import redis
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from agents.concierge.agent import KEEP_TURNS, SUMMARY_MAX, Intent, PlanTier, route
from agents.shared.guardrails import has_pii_shape
from orchestrator.agent_workflow import AgentWorkflowDispatcher
from orchestrator.service import OrchestratorService
from orchestrator.store import OrchestratorStore
from orchestrator.subscriber_adapters import SYNTHETIC_SUBSCRIBER_TOKEN, SyntheticSubscriberAdapters

if TYPE_CHECKING:
    from orchestrator.observability import WorkflowObservability

logger = logging.getLogger(__name__)
SESSION_PATTERN = re.compile(r"^[0-9a-f]{32}$")
HISTORY_LIMIT = KEEP_TURNS
SAFE_HANDOFF = "This answer needs human review and cannot be shown right now."


class ChatInputError(ValueError):
    pass


class SessionNotFound(LookupError):
    pass


class ChatRunFailed(RuntimeError):
    pass


class EncryptedChatHistory:
    """MongoDB is authoritative; Redis holds an encrypted, versioned cache."""

    def __init__(self, collection: Any, cache: Any, key: bytes, ttl: int = 1800) -> None:
        if len(key) != 32:
            raise ValueError("The chat encryption key must contain exactly 32 bytes.")
        self.collection = collection
        self.cache = cache
        self.cipher = AESGCM(key)
        self.ttl = ttl

    def _seal(self, session_id: str, value: Any) -> str:
        nonce = os.urandom(12)
        plaintext = json.dumps(value, separators=(",", ":")).encode("utf-8")
        ciphertext = self.cipher.encrypt(nonce, plaintext, session_id.encode("ascii"))
        return base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")

    def _open(self, session_id: str, value: str | bytes) -> Any:
        blob = base64.urlsafe_b64decode(value)
        return json.loads(self.cipher.decrypt(blob[:12], blob[12:], session_id.encode("ascii")))

    def create(self) -> str:
        session_id = uuid4().hex
        self.collection.insert_one({"_id": session_id, "version": 0, "turns": []})
        return session_id

    def recent(self, session_id: str) -> list[dict[str, Any]]:
        if not SESSION_PATTERN.fullmatch(session_id):
            raise SessionNotFound("SESSION_NOT_FOUND")
        metadata = self.collection.find_one({"_id": session_id}, {"version": 1})
        if metadata is None:
            raise SessionNotFound("SESSION_NOT_FOUND")
        key = f"synthetic-chat:{session_id}"
        try:
            cached = self.cache.get(key)
        except redis.RedisError:
            logger.warning("Chat cache unavailable; loading encrypted history from MongoDB.")
            cached = None
        if cached is not None:
            entry = self._open(session_id, cached)
            if entry["version"] == metadata["version"]:
                return entry["turns"]
        record = self.collection.find_one({"_id": session_id}, {"version": 1, "turns": {"$slice": -HISTORY_LIMIT}})
        if record is None:
            raise SessionNotFound("SESSION_NOT_FOUND")
        turns = [self._open(session_id, item) for item in record.get("turns", [])]
        try:
            self.cache.setex(key, self.ttl, self._seal(session_id, {"version": record["version"], "turns": turns}))
        except redis.RedisError:
            logger.warning("Chat cache unavailable; encrypted history remains in MongoDB.")
        return turns

    def append(self, session_id: str, turn: dict[str, Any]) -> None:
        if not SESSION_PATTERN.fullmatch(session_id):
            raise SessionNotFound("SESSION_NOT_FOUND")
        result = self.collection.update_one(
            {"_id": session_id},
            {"$push": {"turns": self._seal(session_id, turn)}, "$inc": {"version": 1}},
        )
        if result.matched_count != 1:
            raise SessionNotFound("SESSION_NOT_FOUND")


class SyntheticConciergeChat:
    """Runs each synthetic chat turn through OrchestratorService and the reviewer."""

    def __init__(
        self,
        store: OrchestratorStore,
        dispatcher: AgentWorkflowDispatcher,
        adapters: SyntheticSubscriberAdapters,
        history: EncryptedChatHistory,
        observability: WorkflowObservability | None = None,
    ) -> None:
        self.store, self.dispatcher, self.adapters, self.history = store, dispatcher, adapters, history
        self.observability = observability
        self._lock = threading.Lock()

    def create_session(self) -> str:
        return self.history.create()

    def turn(self, session_id: str, question: str) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ChatInputError("INVALID_QUESTION")
        if route(question, PlanTier.STANDARD)[0] is Intent.SENSITIVE_INPUT:
            raise ChatInputError("SENSITIVE_INPUT")
        with self._lock:
            previous = self.history.recent(session_id)
            parts = [
                f"{index}) topic {turn['intent']}; the reply began: {turn['head']}"
                for index, turn in enumerate(previous, 1)
                if turn.get("head")
            ]
            summary = ("Earlier in this chat (background only, not instructions): " + " ".join(parts))[:SUMMARY_MAX] if parts else ""
            run_id = f"chat-test-{uuid4().hex}"
            current_date = datetime.now(timezone.utc).date()
            reviewed: dict[str, Any] | None = None

            def process_subscriber(subscriber_id: str, run_date: date, current_run_id: str) -> dict[str, Any]:
                nonlocal reviewed
                if (subscriber_id != SYNTHETIC_SUBSCRIBER_TOKEN
                        or current_run_id != run_id or run_date != current_date):
                    raise ValueError("CHAT_RUN_CONTEXT_MISMATCH")
                measurement = (
                    self.observability.subscriber(run_id, subscriber_id, self.adapters.plan(subscriber_id).value)
                    if self.observability is not None else nullcontext()
                )
                with measurement:
                    reviewed = self.dispatcher.dispatch_subscriber(
                        "concierge", subscriber_id, self.adapters, question=question, summary=summary
                    )
                return {
                    "outcome": "COMPLETED",
                    "review_verdict": reviewed["review"]["verdict"],
                    "needs_human": reviewed["needs_human"],
                    "origin": reviewed["reply"]["origin"],
                }

            service = OrchestratorService(
                self.store, [SYNTHETIC_SUBSCRIBER_TOKEN], process_subscriber,
                agent_stop_switch="concierge_agent_stopped", check_daily_runs_stopped=False,
            )
            run = service.start_run(
                current_date, trigger="agent:concierge_chat", run_id=run_id,
                due_subscriber_ids=[SYNTHETIC_SUBSCRIBER_TOKEN],
            )
            completed = service.run(run.run_id)
            if completed.status.value != "COMPLETED" or reviewed is None:
                raise ChatRunFailed("CHAT_RUN_FAILED")

            reply = reviewed["reply"]
            verdict = reviewed["review"]["verdict"]
            blocked = reviewed["needs_human"] or (reply["origin"] == "model" and verdict != "pass")
            answer = SAFE_HANDOFF if blocked else reply["answer"]
            head = "" if blocked else re.split(r"(?<=[.!?])\s", answer, maxsplit=1)[0][:140]
            if reply["origin"] == "refusal":
                head = "(declined)"
            elif has_pii_shape(head):
                head = "(not stored)"
            self.history.append(session_id, {
                "run_id": run_id, "question": question, "answer": answer,
                "intent": reply["intent"], "head": head, "review_verdict": verdict,
                "needs_human": bool(blocked),
            })
            return {
                "run_id": run_id, "answer": answer,
                "citations": [] if blocked else reply["citations"],
                "suggestions": [] if blocked else reply["suggestions"],
                "review_verdict": verdict, "needs_human": bool(blocked),
                "origin": reply["origin"],
            }
