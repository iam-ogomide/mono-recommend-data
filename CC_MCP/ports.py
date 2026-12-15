"""Ports for the stored-fact tools (subscriber-from-token reads).

Part of the CreditChek MCP server package. Imports nothing from the rest of the
package, so every other file may import it.

The CreditCliq agent tools in agent_tools.py read facts that CreditCliq itself
stores: the bureau snapshots, prepared answers, approved guidance, repayment
history and recommendations. This server does not own those stores, so each one
is a Protocol (a port). Register the real implementation at startup, exactly as
you register the income resolver and the consent ledger:

    set_snapshot_store(PostgresSnapshotStore(...))

A tool whose store is not registered answers ``not_configured`` and returns no
data. Nothing here falls back to a default, so a missing store cannot leak or
invent a fact.

Rules every implementation must follow
--------------------------------------
* The subscriber is the ONLY key. Never accept a BVN, name or phone: a handle is
  an opaque id (``client.subscriber_handle``) set from the token.
* Return None when there is no record. RAISE when the store cannot be reached;
  never return None for an outage (the tool reports that as retryable).
* Return facts only. No names, phone numbers, account numbers, lender names or
  free text typed by someone outside CreditChek. The tools drop unknown fields
  and the server redacts again, but the port is the first line.

The InMemory* classes behave the same way and exist for development and tests.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, Protocol


# ── PORTS ────────────────────────────────────────────────────────────────────


class SubscriberDirectory(Protocol):
    async def cycle_context(self, subscriber_handle: str) -> Optional[dict[str, Any]]:
        """{"plan": "standard", "subscription_active": True, "cycle_day": 14,
        "bureaus": ["CRC", "FIRSTCENTRAL"], "last_snapshot_date": "2026-10-31"}"""
        ...


class SnapshotStore(Protocol):
    async def latest_diff(self, subscriber_handle: str, bureau: Optional[str]) -> Optional[dict[str, Any]]:
        """The newest snapshot compared with the one before it, for one bureau
        (None = the subscriber's primary bureau). See agent_tools for the shape."""
        ...

    async def fact_hash(self, subscriber_handle: str, bureau: Optional[str]) -> Optional[str]:
        """Hash of the facts a prepared answer must have been built from. A new
        report changes it, so a stale answer can never match."""
        ...

    async def save_snapshot(self, subscriber_handle: str, bureau: str,
                            facts: dict[str, Any], raw_report: dict[str, Any]) -> None:
        """Called by credit.pull_score after a paid pull. ``facts`` is the typed
        summary the agent receives. ``raw_report`` is the bureau's full response and
        holds personal details: ENCRYPT it at rest, keep it dated, and never return
        it to any agent. latest_diff() compares the two newest snapshots, so the
        store (CreditCliq's side) owns the diff rules, for example new_facilities
        from the change in total_loans. RAISE if the write fails."""
        ...


class IdentityVault(Protocol):
    async def resolve_bvn(self, subscriber_handle: str, *, purpose: str,
                          run_id: Optional[str]) -> Optional[str]:
        """The subscriber's BVN, or None if there is none on file. The ONLY place a
        subscriber handle becomes a real identifier. No tool returns the value: it
        goes straight to CreditChek inside one handler. Write an audit row for every
        call (handle, purpose, run_id, time; never the BVN), because the architecture
        logs every unmask. Never reachable from the agent side. RAISE on outage."""
        ...


class AnswerPackStore(Protocol):
    async def get(self, subscriber_handle: str, intent: str) -> Optional[dict[str, Any]]:
        """{"answer": str, "citations": [{"bureau","date"}], "fact_hash": str,
        "built_at": iso8601}. The answer was approved when it was built."""
        ...


class KnowledgeIndex(Protocol):
    async def search(self, query: str, limit: int, topic: Optional[str]) -> list[dict[str, Any]]:
        """Reviewed guidance only, best first, already above the similarity
        threshold: [{"id","title","summary","topic"}]."""
        ...


class RepaymentStore(Protocol):
    async def schedule(self, subscriber_handle: str) -> Optional[dict[str, Any]]:
        """{"mandate_status","next_debit_date","amount_due","frequency","remaining_installments"}"""
        ...

    async def collection_log(self, subscriber_handle: str, limit: int) -> Optional[list[dict[str, Any]]]:
        """Newest first: [{"date","amount","status","reason_code"}]. None = no mandate."""
        ...


class MandateController(Protocol):
    async def pause(self, subscriber_handle: str, *, run_id: Optional[str],
                    idempotency_key: str) -> dict[str, Any]:
        """Pause collections on the subscriber's mandate at RecovaPRO and return
        {"mandate_status": "paused"}. This is the ONLY place the mandate id is used; it
        never reaches an agent. The call is idempotent per ``idempotency_key``: a repeat
        must not pause twice or fail. Must pause ONLY (never debit, resize or cancel).
        RAISE on outage or a provider refusal. The server has already checked consent,
        the agent's tool list and the person's signed confirmation for these exact
        arguments, and that the mandate is active and the terms still match."""
        ...


class RecommendationStore(Protocol):
    async def history(self, subscriber_handle: str, limit: int) -> list[dict[str, Any]]:
        """Newest first: [{"trigger","title","created_at","state"}]."""
        ...

    async def create_draft(self, subscriber_handle: str, run_id: Optional[str],
                           draft: dict[str, Any]) -> dict[str, Any]:
        """Save ONE draft (never published) and return {"draft_id","state","duplicate"}.
        Idempotent per (subscriber, run_id, trigger): a repeat returns the first
        draft with duplicate=True."""
        ...


# ── REGISTRATION ─────────────────────────────────────────────────────────────

_stores: dict[str, Any] = {}


def _set(name: str, store: Any) -> None:
    if store is None:
        _stores.pop(name, None)
    else:
        _stores[name] = store


def get_store(name: str) -> Any:
    return _stores.get(name)


def set_subscriber_directory(s: Optional[SubscriberDirectory]) -> None: _set("directory", s)
def set_snapshot_store(s: Optional[SnapshotStore]) -> None: _set("snapshots", s)
def set_identity_vault(s: Optional[IdentityVault]) -> None: _set("vault", s)
def set_answer_pack_store(s: Optional[AnswerPackStore]) -> None: _set("packs", s)
def set_knowledge_index(s: Optional[KnowledgeIndex]) -> None: _set("knowledge", s)
def set_repayment_store(s: Optional[RepaymentStore]) -> None: _set("repayments", s)
def set_recommendation_store(s: Optional[RecommendationStore]) -> None: _set("recommendations", s)
def set_mandate_controller(s: Optional[MandateController]) -> None: _set("mandates", s)


def clear_stores() -> None:
    _stores.clear()


# ── IN-MEMORY IMPLEMENTATIONS (development and tests) ────────────────────────


class InMemorySubscriberDirectory:
    def __init__(self) -> None:
        self.data: dict[str, dict[str, Any]] = {}

    async def cycle_context(self, subscriber_handle: str) -> Optional[dict[str, Any]]:
        return self.data.get(subscriber_handle)


class InMemorySnapshotStore:
    """Tests can preset ``diffs`` and ``hashes``. Otherwise a diff is worked out from
    the snapshots saved by save_snapshot (a simple version of what the real store does)."""

    def __init__(self) -> None:
        self.diffs: dict[tuple[str, Optional[str]], dict[str, Any]] = {}
        self.hashes: dict[tuple[str, Optional[str]], str] = {}
        self.history: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.raw: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._n = 0

    async def save_snapshot(self, subscriber_handle: str, bureau: str,
                            facts: dict[str, Any], raw_report: dict[str, Any]) -> None:
        self._n += 1
        self.history.setdefault((subscriber_handle, bureau), []).append({**facts, "_n": self._n})
        self.raw.setdefault((subscriber_handle, bureau), []).append(raw_report)

    def _latest(self, handle: str, bureau: Optional[str]) -> tuple[Optional[str], list[dict[str, Any]]]:
        keys = [k for k in self.history if k[0] == handle and (bureau is None or k[1] == bureau)]
        if not keys:
            return None, []
        key = max(keys, key=lambda k: self.history[k][-1]["_n"])
        return key[1], self.history[key]

    async def latest_diff(self, subscriber_handle: str, bureau: Optional[str]) -> Optional[dict[str, Any]]:
        if (subscriber_handle, bureau) in self.diffs:
            return self.diffs[(subscriber_handle, bureau)]
        b, rows = self._latest(subscriber_handle, bureau)
        if not rows:
            return None
        cur, prev = rows[-1], (rows[-2] if len(rows) > 1 else None)
        loans, prev_loans = cur.get("total_loans"), prev.get("total_loans") if prev else None
        return {
            "bureau": b, "score": cur.get("score"), "previous_score": prev.get("score") if prev else None,
            "non_performing": cur.get("non_performing"), "report_date": cur.get("report_date"),
            "previous_report_date": prev.get("report_date") if prev else None,
            "new_facilities": max(0, loans - prev_loans) if isinstance(loans, int) and isinstance(prev_loans, int) else None,
        }

    async def fact_hash(self, subscriber_handle: str, bureau: Optional[str]) -> Optional[str]:
        if (subscriber_handle, bureau) in self.hashes:
            return self.hashes[(subscriber_handle, bureau)]
        _, rows = self._latest(subscriber_handle, bureau)
        if not rows:
            return None
        body = {k: v for k, v in rows[-1].items() if k != "_n"}
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


class InMemoryIdentityVault:
    def __init__(self) -> None:
        self.bvns: dict[str, str] = {}
        self.unmasks: list[dict[str, Any]] = []      # audit rows: never the BVN itself

    async def resolve_bvn(self, subscriber_handle: str, *, purpose: str,
                          run_id: Optional[str]) -> Optional[str]:
        self.unmasks.append({"subscriber": subscriber_handle, "purpose": purpose, "run_id": run_id,
                             "at": datetime.now(timezone.utc).isoformat()})
        return self.bvns.get(subscriber_handle)


class InMemoryAnswerPackStore:
    def __init__(self) -> None:
        self.packs: dict[tuple[str, str], dict[str, Any]] = {}

    async def get(self, subscriber_handle: str, intent: str) -> Optional[dict[str, Any]]:
        return self.packs.get((subscriber_handle, intent))


class InMemoryKnowledgeIndex:
    """Keyword match over a few items. The real index uses embeddings."""

    def __init__(self, items: Optional[list[dict[str, Any]]] = None) -> None:
        self.items = items or []

    async def search(self, query: str, limit: int, topic: Optional[str]) -> list[dict[str, Any]]:
        words = {w for w in query.lower().split() if len(w) > 2}
        scored = []
        for it in self.items:
            if topic and it.get("topic") != topic:
                continue
            text = f"{it.get('title', '')} {it.get('summary', '')}".lower()
            hits = sum(1 for w in words if w in text)
            if hits:
                scored.append((hits, it))
        scored.sort(key=lambda p: -p[0])
        return [it for _, it in scored[:limit]]


class InMemoryRepaymentStore:
    def __init__(self) -> None:
        self.schedules: dict[str, dict[str, Any]] = {}
        self.logs: dict[str, list[dict[str, Any]]] = {}

    async def schedule(self, subscriber_handle: str) -> Optional[dict[str, Any]]:
        return self.schedules.get(subscriber_handle)

    async def collection_log(self, subscriber_handle: str, limit: int) -> Optional[list[dict[str, Any]]]:
        rows = self.logs.get(subscriber_handle)
        return None if rows is None else rows[:limit]


class InMemoryMandateController:
    def __init__(self, repayments: Optional["InMemoryRepaymentStore"] = None) -> None:
        self.repayments = repayments
        self.calls: list[dict[str, Any]] = []
        self._done: dict[str, dict[str, Any]] = {}

    async def pause(self, subscriber_handle: str, *, run_id: Optional[str],
                    idempotency_key: str) -> dict[str, Any]:
        if idempotency_key in self._done:
            return self._done[idempotency_key]
        self.calls.append({"subscriber": subscriber_handle, "run_id": run_id, "key": idempotency_key})
        if self.repayments and subscriber_handle in self.repayments.schedules:
            self.repayments.schedules[subscriber_handle]["mandate_status"] = "paused"
        self._done[idempotency_key] = {"mandate_status": "paused"}
        return self._done[idempotency_key]


class InMemoryRecommendationStore:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {}
        self._by_key: dict[tuple[str, Optional[str], str], dict[str, Any]] = {}

    async def history(self, subscriber_handle: str, limit: int) -> list[dict[str, Any]]:
        return list(reversed(self.rows.get(subscriber_handle, [])))[:limit]

    async def create_draft(self, subscriber_handle: str, run_id: Optional[str],
                           draft: dict[str, Any]) -> dict[str, Any]:
        key = (subscriber_handle, run_id, str(draft.get("trigger")))
        if run_id and key in self._by_key:
            return {**self._by_key[key], "duplicate": True}
        row = {"draft_id": uuid.uuid4().hex, "state": "draft"}
        self.rows.setdefault(subscriber_handle, []).append({
            "trigger": draft.get("trigger"), "title": draft.get("title"),
            "created_at": datetime.now(timezone.utc).isoformat(), "state": "draft",
            "body": draft.get("body"), "actions": draft.get("actions"), **row})
        if run_id:
            self._by_key[key] = row
        return {**row, "duplicate": False}