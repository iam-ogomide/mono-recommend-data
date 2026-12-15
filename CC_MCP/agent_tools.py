"""Agent-facing tools: stored facts for the ONE subscriber the token is bound to.

Part of the CreditChek MCP server package. Import order: auth, tools, ports,
agent_tools, redaction, policy, server.

Why these exist
---------------
The architecture says tools are purpose-built and never mirror a raw API. The
older kyc_, credit_ and recovapro_ tools take a BVN or a mandate id as an
argument, so a CreditCliq agent could name someone else; they stay closed to
agents. These tools take NO subject argument. The subscriber is
``client.subscriber_handle``, set by auth for one run, and the data comes from
CreditCliq's own stores through the ports in ports.py. None of them calls
CreditChek, so none of them is billed.

Names are dotted (credit.get_snapshot_diff) because the agent SKILL.md files,
their tools.yaml and the architecture all use them. Dispatch is by name, not by
prefix, so a dotted name can never fall into the credit_ or recovapro_ handlers.

Two tools need a person: credit.request_refresh (a paid pull the subscriber asks for in
chat) and repayment.propose_pause (pause collections). Neither runs on its first call: the
server answers confirmation_required (input_required for clients that can ask), the app
shows the exact terms, its backend mints a single-use confirmation bound to this tool,
subscriber, run, agent and arguments, and the same call is retried with it. A refresh is
keyed by its confirmation, so a retry replays free. The pause is handed to the
MandateController port (no RecovaPRO endpoint is hard-wired here) and only after the
mandate is active and the date the person saw is still the next debit date.

One tool here IS paid and unattended: credit.pull_score. It is the scheduled monthly pull, so it
asks for no person's confirmation (consent, the run's quota and the tenant budget
still apply) and it sits behind its own scope, credit:pull, which only the Credit
Monitor's run grants should carry. It resolves the subscriber to a BVN through the
identity vault (ports.IdentityVault) inside the handler and sends the BVN to
CreditChek through the same upstream code the credit_* tools use; the BVN is never
returned or logged. Its idempotency key is derived here (subscriber, bureau, month),
so a retry or a second run in the same cycle cannot pay twice.

Not in this file (later steps): credit.pull_report_facts and credit.request_refresh,
repayment.propose_pause (T3), and any telco tool.

Environment
-----------
MCP_STORE_TIMEOUT_MS   per store call, milliseconds        (default 3000)
MCP_DRAFT_SCREENS      comma list of app screens an action may open; mirror the
                       agents' assets/actions.json        (default below)
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

from .auth import ClientContext, ClientType, _env_int, _err, mask
from .ports import get_store
from .tools import TOOLS, TOOL_INDEX, _find_value, _num, _tool, handle_credit_tool

_AGENT_CLIENTS = frozenset({ClientType.CREDITCLIQ_AGENT, ClientType.INTERNAL})

BUREAUS = ("CRC", "FIRSTCENTRAL", "CREDIT_REGISTRY")
FACILITY_KINDS = ("facility", "enquiry")
FACILITY_TYPES = ("LOAN", "CREDIT_CARD", "OVERDRAFT", "MORTGAGE", "OTHER")      # unknown -> OTHER
AMOUNT_BANDS = ("BELOW_50K", "50K_TO_200K", "200K_TO_1M", "ABOVE_1M", "UNKNOWN")
MANDATE_STATUSES = ("active", "paused", "cancelled", "completed", "unknown")
COLLECTION_STATUSES = ("success", "failed", "pending", "unknown")
REASON_CODES = ("insufficient_funds", "bank_declined", "account_closed", "mandate_inactive", "other")
TRIGGERS = ("SCORE_DROP", "LOW_SCORE", "POOR_REPAYMENT", "NEW_FACILITY", "FAILED_REPAYMENT", "INCOME_TIP")
_DEFAULT_SCREENS = "report,tips_repayment,tips_general,dispute_steps,schedule,income,settings"

# Tools that spend money. policy._paid_units reads this, because prefix matching
# (kyc_, credit_) cannot see a dotted name and would treat them as free.
PAID_AGENT_TOOLS = frozenset({"credit.pull_score", "credit.request_refresh"})
# Tools that ALWAYS need a person's signed confirmation, whatever MCP_CONFIRM_CLIENT_TYPES says.
CONFIRMED_TOOLS = frozenset({"credit.request_refresh", "repayment.propose_pause"})
# Paid tools that run without a person present (the scheduled cycle), so they are
# exempt from the confirmation rule. Keep this list as short as the architecture allows.
UNATTENDED_PAID_TOOLS = frozenset({"credit.pull_score"})
_BUREAU_TOOL = {"CRC": "credit_crc_individual", "FIRSTCENTRAL": "credit_firstcentral_individual",
                "CREDIT_REGISTRY": "credit_registry_individual"}
_WAT = timezone(timedelta(hours=1))

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_CODE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")

MAX_TITLE, MAX_BODY, MAX_ACTIONS, MAX_LABEL = 60, 400, 3, 40
MAX_ANSWER, MAX_SUMMARY, MAX_TITLE_KB = 1200, 600, 120


# ── TOOL DEFINITIONS ─────────────────────────────────────────────────────────

_READ = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}
_WRITE = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
_NO_ARGS = " Takes no subject argument: the subscriber comes from the token."

_AGENT_TOOLS: list[dict[str, Any]] = [
    _tool("subscriber.get_cycle_context",
          "The subscriber's plan, whether the subscription is active, the cycle day, which "
          "bureaus apply and the date of the last stored report. Call first in a monthly run "
          "to skip lapsed subscriptions." + _NO_ARGS,
          {}, [], dict(_READ)),
    _tool("credit.pull_score",
          "PAID. Pull the subscriber's score and report aggregates from ONE bureau for this "
          "cycle, store the dated snapshot, and return typed facts (score, non-performing "
          "count, loan counts, balances, report date). At most one pull per subscriber, "
          "bureau and month: a repeat returns the first result at no charge. Needs the "
          "subscriber's consent and the credit:pull scope, which only the scheduled monthly "
          "review holds." + _NO_ARGS,
          {"bureau": {"type": "string", "enum": list(BUREAUS), "description": "Bureau to pull"}},
          ["bureau"], {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                       "openWorldHint": True}),
    _tool("credit.request_refresh",
          "PAID, and a person must approve it. Refresh the subscriber's report from ONE bureau "
          "because they asked for it. The first call returns confirmation_required "
          "(input_required for clients that can ask); the app shows the cost, the person approves "
          "with biometrics, and the call is retried with the confirmation. Returns the same typed "
          "facts as credit.pull_score and stores the new snapshot." + _NO_ARGS,
          {"bureau": {"type": "string", "enum": list(BUREAUS), "description": "Bureau to refresh"}},
          ["bureau"], {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                       "openWorldHint": True}),
    _tool("repayment.propose_pause",
          "Propose pausing the subscriber's collections. Nothing changes until a person approves "
          "the exact terms in the app: the first call returns confirmation_required "
          "(input_required for clients that can ask), and the call is retried with the "
          "confirmation. Pauses only; it never debits, resizes or cancels a mandate. Pass the next "
          "debit date the person was shown, so an approval cannot apply to changed terms." + _NO_ARGS,
          {"expected_next_debit_date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$",
                                        "description": "YYYY-MM-DD, as shown to the person"}},
          ["expected_next_debit_date"],
          {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True}),
    _tool("credit.get_snapshot_diff",
          "What changed between the subscriber's two most recent STORED bureau reports: "
          "score, previous score, change, non-performing count, new facilities and enquiries "
          "(type, date and amount band only, never a lender name). Reads the store; no bureau "
          "pull, no charge. One bureau per call, never merged." + _NO_ARGS,
          {"bureau": {"type": "string", "enum": list(BUREAUS),
                      "description": "Bureau to read; omit for the subscriber's primary bureau"}},
          [], dict(_READ)),
    _tool("credit.get_answer_pack",
          "A prepared, already-approved answer for a known intent (for example score_change), "
          "valid only while the subscriber's facts are unchanged. A stale or missing pack is "
          "reported as not_found, and the caller then answers live." + _NO_ARGS,
          {"intent": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,47}$",
                      "description": "Canonical intent, lower case with underscores"}},
          ["intent"], dict(_READ)),
    _tool("knowledge.search",
          "Search approved credit guidance (reviewed content only). Returns at most 3 items "
          "above the similarity threshold. Contains no personal data, so never put an "
          "identifier in the query; a query that looks like one is refused.",
          {"query": {"type": "string", "description": "What to look up, 3 to 300 characters"},
           "topic": {"type": "string", "pattern": "^[a-z][a-z0-9_-]{1,31}$",
                     "description": "Optional guidance topic"}},
          ["query"], dict(_READ)),
    _tool("repayment.get_schedule",
          "The subscriber's repayment schedule: mandate status, next debit date, amount due, "
          "frequency and instalments left. No mandate id, account number or bank detail." + _NO_ARGS,
          {}, [], dict(_READ)),
    _tool("repayment.get_collection_log",
          "The subscriber's most recent collection attempts, newest first: date, amount, "
          "status and a reason code for a failure." + _NO_ARGS,
          {"limit": {"type": "integer", "minimum": 1, "maximum": 10,
                     "description": "How many attempts, default 5"}},
          [], dict(_READ)),
    _tool("recommendation.get_history",
          "The subscriber's earlier recommendations (trigger, title, date, state), newest "
          "first, so a new message does not repeat an old one." + _NO_ARGS,
          {"limit": {"type": "integer", "minimum": 1, "maximum": 20,
                     "description": "How many items, default 10"}},
          [], dict(_READ)),
    _tool("recommendation.create_draft",
          "Save ONE recommendation as a DRAFT for the subscriber. This never publishes or "
          "sends anything; the Recommendation Manager applies review and approval. Repeating "
          "the call for the same run and trigger returns the first draft." + _NO_ARGS,
          {"trigger": {"type": "string", "enum": list(TRIGGERS)},
           "title": {"type": "string", "description": f"At most {MAX_TITLE} characters"},
           "body": {"type": "string", "description": f"At most {MAX_BODY} characters"},
           "actions": {"type": "array", "maxItems": MAX_ACTIONS,
                       "description": "Up to 3 in-app actions",
                       "items": {"type": "object", "properties": {
                           "label": {"type": "string"}, "screen": {"type": "string"}},
                           "required": ["label", "screen"]}}},
          ["trigger", "title", "body"], dict(_WRITE)),
]

AGENT_TOOL_NAMES = frozenset(t["name"] for t in _AGENT_TOOLS)

# Agent-facing names for tools that already exist under an older name. The agents' SKILL.md and
# tools.yaml call the income tool income.get_insight_summary; the server's tool is
# income_get_insight. Both names run the SAME handler with the same scope, consent and redaction,
# and every decision and audit row records the name the caller used. CreditCliq agents are offered
# the dotted name only (see policy._CREDITCLIQ_DEFAULT_TOOLS); other client types keep the old one.
TOOL_ALIASES: dict[str, str] = {"income.get_insight_summary": "income_get_insight"}

for _t in _AGENT_TOOLS:
    if _t["name"] not in TOOL_INDEX:
        TOOLS.append(_t)
        TOOL_INDEX[_t["name"]] = _t

for _alias, _target in TOOL_ALIASES.items():
    if _alias not in TOOL_INDEX:
        _t = {**TOOL_INDEX[_target], "name": _alias}
        TOOLS.append(_t)
        TOOL_INDEX[_alias] = _t


# ── ALLOWLISTS AND OUTPUT SCHEMAS (used by redaction.py) ─────────────────────
# Lower-case dotted paths; list positions are ignored. Everything not named is
# dropped before the result leaves the server.

AGENT_ALLOW: dict[str, frozenset[str]] = {
    "subscriber.get_cycle_context": frozenset({
        "plan", "subscription_active", "cycle_day", "bureaus", "last_snapshot_date"}),
    "credit.pull_score": frozenset({
        "bureau", "score", "non_performing", "total_loans", "active_loans", "overdue_accounts",
        "max_days_overdue", "total_outstanding", "total_overdue", "report_date", "snapshot_saved"}),
    "repayment.propose_pause": frozenset({"mandate_status", "paused"}),
    "credit.get_snapshot_diff": frozenset({
        "bureau", "scale_max", "score", "previous_score", "score_change", "non_performing",
        "new_facilities", "new_enquiries", "report_date", "previous_report_date",
        "new_items.kind", "new_items.type", "new_items.date", "new_items.amount_band"}),
    "credit.get_answer_pack": frozenset({
        "intent", "answer", "built_at", "citations.bureau", "citations.date"}),
    "knowledge.search": frozenset({
        "count", "results.id", "results.title", "results.summary", "results.topic"}),
    "repayment.get_schedule": frozenset({
        "mandate_status", "next_debit_date", "amount_due", "frequency", "remaining_installments"}),
    "repayment.get_collection_log": frozenset({
        "attempts.date", "attempts.amount", "attempts.status", "attempts.reason_code"}),
    "recommendation.get_history": frozenset({
        "items.trigger", "items.title", "items.created_at", "items.state"}),
    "recommendation.create_draft": frozenset({"draft_id", "state", "duplicate"}),
}

# Fields that hold our own identifiers. A random hex id can contain a run of 10 or
# 11 digits, which the pattern scan would take for a NUBAN or BVN.
AGENT_SCAN_EXEMPT_KEYS = frozenset({"draft_id", "id"})

_NUM_OR_NULL = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_STR_OR_NULL = {"anyOf": [{"type": "string"}, {"type": "null"}]}
_INT_OR_NULL = {"anyOf": [{"type": "integer"}, {"type": "null"}]}

# These shapes are built in THIS file, so (unlike the upstream-shaped tools) they
# can be typed. additionalProperties stays open so a later field is not a break.
AGENT_OUTPUT_SUCCESS: dict[str, dict[str, Any]] = {
    "subscriber.get_cycle_context": {"type": "object", "properties": {
        "plan": _STR_OR_NULL, "subscription_active": {"type": "boolean"}, "cycle_day": _INT_OR_NULL,
        "bureaus": {"type": "array", "items": {"type": "string"}},
        "last_snapshot_date": _STR_OR_NULL}, "additionalProperties": True},
    "credit.pull_score": {"type": "object", "properties": {
        "bureau": {"type": "string"}, "score": _NUM_OR_NULL, "non_performing": _INT_OR_NULL,
        "total_loans": _INT_OR_NULL, "active_loans": _INT_OR_NULL, "overdue_accounts": _INT_OR_NULL,
        "max_days_overdue": _INT_OR_NULL, "total_outstanding": _NUM_OR_NULL,
        "total_overdue": _NUM_OR_NULL, "report_date": _STR_OR_NULL,
        "snapshot_saved": {"type": "boolean"}}, "additionalProperties": True},
    "repayment.propose_pause": {"type": "object", "properties": {
        "mandate_status": {"type": "string"}, "paused": {"type": "boolean"}}, "additionalProperties": True},
    "credit.get_snapshot_diff": {"type": "object", "properties": {
        "bureau": {"type": "string"}, "scale_max": _INT_OR_NULL, "score": _NUM_OR_NULL,
        "previous_score": _NUM_OR_NULL, "score_change": _NUM_OR_NULL,
        "non_performing": _INT_OR_NULL, "new_facilities": _INT_OR_NULL, "new_enquiries": _INT_OR_NULL,
        "report_date": _STR_OR_NULL, "previous_report_date": _STR_OR_NULL,
        "new_items": {"type": "array", "items": {"type": "object", "properties": {
            "kind": {"type": "string"}, "type": {"type": "string"}, "date": _STR_OR_NULL,
            "amount_band": {"type": "string"}}, "additionalProperties": True}}},
        "additionalProperties": True},
    "credit.get_answer_pack": {"type": "object", "properties": {
        "intent": {"type": "string"}, "answer": {"type": "string"}, "built_at": _STR_OR_NULL,
        "citations": {"type": "array", "items": {"type": "object", "properties": {
            "bureau": {"type": "string"}, "date": _STR_OR_NULL}, "additionalProperties": True}}},
        "additionalProperties": True},
    "knowledge.search": {"type": "object", "properties": {
        "count": {"type": "integer"},
        "results": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "title": {"type": "string"}, "summary": {"type": "string"},
            "topic": _STR_OR_NULL}, "additionalProperties": True}}}, "additionalProperties": True},
    "repayment.get_schedule": {"type": "object", "properties": {
        "mandate_status": {"type": "string"}, "next_debit_date": _STR_OR_NULL,
        "amount_due": _NUM_OR_NULL, "frequency": _STR_OR_NULL,
        "remaining_installments": _INT_OR_NULL}, "additionalProperties": True},
    "repayment.get_collection_log": {"type": "object", "properties": {
        "attempts": {"type": "array", "items": {"type": "object", "properties": {
            "date": _STR_OR_NULL, "amount": _NUM_OR_NULL, "status": {"type": "string"},
            "reason_code": _STR_OR_NULL}, "additionalProperties": True}}}, "additionalProperties": True},
    "recommendation.get_history": {"type": "object", "properties": {
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "trigger": _STR_OR_NULL, "title": _STR_OR_NULL, "created_at": _STR_OR_NULL,
            "state": _STR_OR_NULL}, "additionalProperties": True}}}, "additionalProperties": True},
    "recommendation.create_draft": {"type": "object", "properties": {
        "draft_id": {"type": "string"}, "state": {"type": "string"}, "duplicate": {"type": "boolean"}},
        "additionalProperties": True},
}


AGENT_ALLOW["credit.request_refresh"] = AGENT_ALLOW["credit.pull_score"]
AGENT_OUTPUT_SUCCESS["credit.request_refresh"] = AGENT_OUTPUT_SUCCESS["credit.pull_score"]


# ── HELPERS ──────────────────────────────────────────────────────────────────


class _StoreFailed(Exception):
    pass


def _int(v: Any) -> Optional[int]:
    n = _num(v)
    return int(n) if n is not None and n == int(n) else None


def _day(v: Any) -> Optional[str]:
    """YYYY-MM-DD, or None. Accepts a date, a datetime or an ISO string."""
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, str) and _DATE.match(v):
        try:
            return datetime.strptime(v[:10], "%Y-%m-%d").date().isoformat()
        except ValueError:
            return None
    return None


def _stamp(v: Any) -> Optional[str]:
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, str) and _DATE.match(v) and len(v) <= 40 and _day(v):
        return v
    return None


def _pick(v: Any, allowed: tuple[str, ...], default: Optional[str]) -> Optional[str]:
    """A value from a closed list. Anything else becomes the default (OTHER, unknown)."""
    s = str(v).strip() if v is not None else ""
    for a in allowed:
        if s.lower() == a.lower():
            return a
    return default


def _text(v: Any, limit: int) -> Optional[str]:
    return v.strip()[:limit] if isinstance(v, str) and v.strip() else None


def _screens() -> frozenset[str]:
    return frozenset(s.strip() for s in os.getenv("MCP_DRAFT_SCREENS", _DEFAULT_SCREENS).split(",") if s.strip())


def _pii_hits(*texts: str) -> list[str]:
    from .redaction import scan_for_pii          # back-edge: redaction imports this file
    return scan_for_pii(list(texts))


async def _io(coro: Awaitable[Any]) -> Any:
    try:
        return await asyncio.wait_for(coro, _env_int("MCP_STORE_TIMEOUT_MS", 3000) / 1000)
    except Exception as e:
        logger.error("Agent tool store call failed: %s", type(e).__name__)
        raise _StoreFailed() from e


_STORE_FAILED = lambda: _err("The data source could not be reached", code="upstream_error", retryable=True)  # noqa: E731


def _gate(client: ClientContext, store_key: str, label: str, *, needs_subject: bool = True
          ) -> tuple[Any, Optional[dict[str, Any]]]:
    if client.client_type not in _AGENT_CLIENTS:
        return None, _err("This client type may not call this tool", code="not_permitted", retryable=False)
    if needs_subject and not client.subscriber_handle:
        return None, _err("This token is not bound to a subscriber", code="no_subscriber", retryable=False)
    store = get_store(store_key)
    if store is None:
        return None, _err(f"{label} is not configured", code="not_configured", retryable=False)
    return store, None


def _not_found(what: str) -> dict[str, Any]:
    return _err(f"No {what} for this subscriber", code="not_found", retryable=False)


def _limit(args: dict[str, Any], default: int, maximum: int) -> Optional[int]:
    v = args.get("limit")
    if v is None:
        return default
    return v if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= maximum else None


# ── HANDLERS ─────────────────────────────────────────────────────────────────


async def _cycle_context(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    store, bad = _gate(client, "directory", "The subscriber directory")
    if bad:
        return bad
    try:
        ctx = await _io(store.cycle_context(client.subscriber_handle))
    except _StoreFailed:
        return _STORE_FAILED()
    if not isinstance(ctx, dict):
        return _not_found("subscription")
    plan = ctx.get("plan")
    day = _int(ctx.get("cycle_day"))
    return {
        "plan": plan if isinstance(plan, str) and re.match(r"^[a-z0-9_-]{1,32}$", plan) else None,
        "subscription_active": bool(ctx.get("subscription_active")),
        "cycle_day": day if day is not None and 1 <= day <= 31 else None,
        "bureaus": [b for b in (_pick(x, BUREAUS, None) for x in (ctx.get("bureaus") or [])) if b],
        "last_snapshot_date": _day(ctx.get("last_snapshot_date")),
    }


async def _snapshot_diff(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    bureau = None
    if args.get("bureau") is not None:
        bureau = _pick(args["bureau"], BUREAUS, None)
        if bureau is None:
            return _err("bureau must be one of: " + ", ".join(BUREAUS), code="invalid_input", retryable=False)
    store, bad = _gate(client, "snapshots", "The snapshot store")
    if bad:
        return bad
    try:
        d = await _io(store.latest_diff(client.subscriber_handle, bureau))
    except _StoreFailed:
        return _STORE_FAILED()
    if not isinstance(d, dict):
        return _not_found("stored report")
    score, prev = _num(d.get("score")), _num(d.get("previous_score"))
    change = _num(d.get("score_change"))
    if change is None and score is not None and prev is not None:
        change = round(score - prev, 4)          # arithmetic on two bureau scores, not a score of ours
    items = []
    for it in (d.get("new_items") or [])[:10]:
        if not isinstance(it, dict):
            continue
        items.append({"kind": _pick(it.get("kind"), FACILITY_KINDS, "facility"),
                      "type": _pick(it.get("type"), FACILITY_TYPES, "OTHER"),
                      "date": _day(it.get("date")),
                      "amount_band": _pick(it.get("amount_band"), AMOUNT_BANDS, "UNKNOWN")})
    return {
        "bureau": _pick(d.get("bureau"), BUREAUS, bureau or "CRC"),
        "scale_max": _int(d.get("scale_max")),
        "score": score, "previous_score": prev, "score_change": change,
        "non_performing": _int(d.get("non_performing")),
        "new_facilities": _int(d.get("new_facilities")),
        "new_enquiries": _int(d.get("new_enquiries")),
        "report_date": _day(d.get("report_date")),
        "previous_report_date": _day(d.get("previous_report_date")),
        "new_items": items,
    }


async def _answer_pack(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    intent = args.get("intent")
    if not isinstance(intent, str) or not re.match(r"^[a-z][a-z0-9_]{1,47}$", intent):
        return _err("intent has an invalid format", code="invalid_input", retryable=False)
    packs, bad = _gate(client, "packs", "The answer-pack store")
    if bad:
        return bad
    # A pack is served only against a CURRENT fact hash. Without the snapshot
    # store there is nothing to compare, so refuse rather than risk a stale answer.
    snaps = get_store("snapshots")
    if snaps is None:
        return _err("The snapshot store is not configured", code="not_configured", retryable=False)
    try:
        pack = await _io(packs.get(client.subscriber_handle, intent))
        current = await _io(snaps.fact_hash(client.subscriber_handle, None)) if pack else None
    except _StoreFailed:
        return _STORE_FAILED()
    if not isinstance(pack, dict) or not current:
        return _not_found("current prepared answer")
    built = pack.get("fact_hash")
    if not (isinstance(built, str) and hmac.compare_digest(built, str(current))):
        return _not_found("current prepared answer")        # the report changed: answer live
    answer = _text(pack.get("answer"), MAX_ANSWER)
    if not answer:
        return _not_found("current prepared answer")
    cites = [{"bureau": _pick(c.get("bureau"), BUREAUS, "CRC"), "date": _day(c.get("date"))}
             for c in (pack.get("citations") or [])[:5] if isinstance(c, dict)]
    return {"intent": intent, "answer": answer, "citations": cites, "built_at": _stamp(pack.get("built_at"))}


async def _knowledge_search(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    query = args.get("query")
    if not isinstance(query, str) or not 3 <= len(query.strip()) <= 300:
        return _err("query must be 3 to 300 characters", code="invalid_input", retryable=False)
    topic = args.get("topic")
    if topic is not None and not (isinstance(topic, str) and re.match(r"^[a-z][a-z0-9_-]{1,31}$", topic)):
        return _err("topic has an invalid format", code="invalid_input", retryable=False)
    if _pii_hits(query):                                   # never echo the query
        return _err("The query looks like it contains an identifier; remove it and try again",
                    code="invalid_input", retryable=False)
    index, bad = _gate(client, "knowledge", "The knowledge base", needs_subject=False)
    if bad:
        return bad
    try:
        rows = await _io(index.search(query.strip(), 3, topic))
    except _StoreFailed:
        return _STORE_FAILED()
    out = []
    for r in (rows or [])[:3]:
        if not isinstance(r, dict):
            continue
        rid, title, summary = _text(r.get("id"), 64), _text(r.get("title"), MAX_TITLE_KB), _text(r.get("summary"), MAX_SUMMARY)
        if rid and title and summary:
            out.append({"id": rid, "title": title, "summary": summary,
                        "topic": r["topic"] if isinstance(r.get("topic"), str) and re.match(r"^[a-z][a-z0-9_-]{1,31}$", r["topic"]) else None})
    return {"results": out, "count": len(out)}


async def _repayment_schedule(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    store, bad = _gate(client, "repayments", "The repayment store")
    if bad:
        return bad
    try:
        s = await _io(store.schedule(client.subscriber_handle))
    except _StoreFailed:
        return _STORE_FAILED()
    if not isinstance(s, dict):
        return _not_found("repayment mandate")
    freq = s.get("frequency")
    return {
        "mandate_status": _pick(s.get("mandate_status"), MANDATE_STATUSES, "unknown"),
        "next_debit_date": _day(s.get("next_debit_date")),
        "amount_due": _num(s.get("amount_due")),
        "frequency": freq.lower() if isinstance(freq, str) and _CODE.match(freq.lower()) else None,
        "remaining_installments": _int(s.get("remaining_installments")),
    }


async def _collection_log(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    limit = _limit(args, 5, 10)
    if limit is None:
        return _err("limit is out of range", code="invalid_input", retryable=False)
    store, bad = _gate(client, "repayments", "The repayment store")
    if bad:
        return bad
    try:
        rows = await _io(store.collection_log(client.subscriber_handle, limit))
    except _StoreFailed:
        return _STORE_FAILED()
    if rows is None:
        return _not_found("repayment mandate")
    out = []
    for r in rows[:limit]:
        if isinstance(r, dict):
            out.append({"date": _day(r.get("date")), "amount": _num(r.get("amount")),
                        "status": _pick(r.get("status"), COLLECTION_STATUSES, "unknown"),
                        "reason_code": _pick(r.get("reason_code"), REASON_CODES, "other")
                        if str(r.get("status", "")).lower() == "failed" else None})
    return {"attempts": out}


async def _rec_history(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    limit = _limit(args, 10, 20)
    if limit is None:
        return _err("limit is out of range", code="invalid_input", retryable=False)
    store, bad = _gate(client, "recommendations", "The recommendation store")
    if bad:
        return bad
    try:
        rows = await _io(store.history(client.subscriber_handle, limit))
    except _StoreFailed:
        return _STORE_FAILED()
    items = []
    for r in (rows or [])[:limit]:
        if isinstance(r, dict):
            state = r.get("state")
            items.append({"trigger": _pick(r.get("trigger"), TRIGGERS, "OTHER") if r.get("trigger") else None,
                          "title": _text(r.get("title"), MAX_TITLE), "created_at": _stamp(r.get("created_at")),
                          "state": state.lower() if isinstance(state, str) and _CODE.match(state.lower()) else None})
    return {"items": items}


async def _create_draft(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    def bad_input(msg: str) -> dict[str, Any]:
        return _err(msg, code="invalid_input", retryable=False)

    trigger = _pick(args.get("trigger"), TRIGGERS, None)
    if trigger is None:
        return bad_input("trigger must be one of: " + ", ".join(TRIGGERS))
    title, body = args.get("title"), args.get("body")
    if not isinstance(title, str) or not title.strip() or len(title) > MAX_TITLE:
        return bad_input(f"title must be 1 to {MAX_TITLE} characters")
    if not isinstance(body, str) or not body.strip() or len(body) > MAX_BODY:
        return bad_input(f"body must be 1 to {MAX_BODY} characters")
    raw_actions = args.get("actions") or []
    if not isinstance(raw_actions, list) or len(raw_actions) > MAX_ACTIONS:
        return bad_input(f"actions must be a list of at most {MAX_ACTIONS}")
    screens, actions = _screens(), []
    for a in raw_actions:
        label = a.get("label") if isinstance(a, dict) else None
        screen = a.get("screen") if isinstance(a, dict) else None
        if not (isinstance(label, str) and 0 < len(label.strip()) <= MAX_LABEL and screen in screens):
            return bad_input("each action needs a label and a screen from the allowed list")
        actions.append({"label": label.strip(), "screen": screen})
    if _pii_hits(title, body, *[a["label"] for a in actions]):
        return bad_input("The draft contains something that looks like an identifier")
    store, bad = _gate(client, "recommendations", "The recommendation store")
    if bad:
        return bad
    draft = {"trigger": trigger, "title": title.strip(), "body": body.strip(), "actions": actions}
    try:
        saved = await _io(store.create_draft(client.subscriber_handle, client.run_id, draft))
    except _StoreFailed:
        return _STORE_FAILED()
    if not isinstance(saved, dict) or not saved.get("draft_id"):
        return _err("The draft could not be saved", code="upstream_error", retryable=True)
    logger.info("Draft saved: subscriber %s trigger %s", mask(client.subscriber_handle), trigger)
    return {"draft_id": str(saved["draft_id"]), "state": "draft", "duplicate": bool(saved.get("duplicate"))}


_DATE_FORMATS = ("%d-%b-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y", "%b %d, %Y")


def _bureau_date(v: Any) -> Optional[str]:
    d = _day(v)
    if d or not isinstance(v, str):
        return d
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(v.strip()[:20], fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _kset(*names: str) -> frozenset[str]:
    return frozenset(names)


def _map_bureau_facts(payload: dict[str, Any], bureau: str) -> Optional[dict[str, Any]]:
    """Typed facts from a bureau response. Field names come from real CRC and FirstCentral
    individual responses (see redaction._BUREAU_SCORE_FIELDS); anything missing is None,
    never zero. Per-loan and enquiry blocks have no sample yet, so nothing is read from them."""
    raw_score = _find_value(payload, _kset("creditscore"))
    if isinstance(raw_score, dict):
        raw_score = _find_value(raw_score, _kset("score", "value", "creditscore"))
    facts = {
        "bureau": bureau,
        "score": _num(raw_score),
        "non_performing": _int(_find_value(payload, _kset("totalnoofdelinquentfacilities"))),
        "total_loans": _int(_find_value(payload, _kset("totalnoofloans"))),
        "active_loans": _int(_find_value(payload, _kset("totalnoofactiveloans"))),
        "overdue_accounts": _int(_find_value(payload, _kset("totalnoofoverdueaccounts"))),
        "max_days_overdue": _int(_find_value(payload, _kset("maxnoofdays"))),
        "total_outstanding": _num(_find_value(payload, _kset("totaloutstanding"))),
        "total_overdue": _num(_find_value(payload, _kset("totaloverdue"))),
        # the bureau's own report date wins over the date we searched
        "report_date": _bureau_date(_find_value(payload, _kset("lastreporteddate"))
                                    or _find_value(payload, _kset("searcheddate"))),
    }
    return facts if any(v is not None for k, v in facts.items() if k not in ("bureau", "report_date")) else None


def default_idempotency_key(client: ClientContext, tool_name: str, arguments: dict[str, Any],
                            confirmation_jti: Optional[str] = None) -> Optional[str]:
    """Server-derived, used INSTEAD of a caller-supplied key.
    credit.pull_score:      subscriber + bureau + month (Nigerian time), the architecture's
                            subscriber_token:bureau:cycle, so a cycle is never charged twice.
    credit.request_refresh: the confirmation's id, so one approval pays once and a retry of
                            the same approval replays free; a NEW approval is a new refresh.
    The subscriber is hashed, so the ledger never holds the handle here."""
    if tool_name == "credit.request_refresh":
        return f"refresh:{confirmation_jti}" if confirmation_jti else None
    if tool_name != "credit.pull_score" or not client.subscriber_handle:
        return None
    bureau = _pick(arguments.get("bureau"), BUREAUS, None)
    if bureau is None:
        return None
    who = hashlib.sha256(client.subscriber_handle.encode()).hexdigest()[:20]
    return f"pull:{who}:{bureau}:{datetime.now(_WAT).strftime('%Y-%m')}"


async def _paid_pull(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    """Shared by credit.pull_score (scheduled) and credit.request_refresh (confirmed)."""
    bureau = _pick(args.get("bureau"), BUREAUS, None)
    if bureau is None:
        return _err("bureau must be one of: " + ", ".join(BUREAUS), code="invalid_input", retryable=False)
    # Everything that can be checked for free is checked BEFORE the paid call.
    vault, bad = _gate(client, "vault", "The identity vault")
    if bad:
        return bad
    snaps = get_store("snapshots")
    if snaps is None:
        return _err("The snapshot store is not configured", code="not_configured", retryable=False)
    try:
        bvn = await _io(vault.resolve_bvn(client.subscriber_handle, purpose="credit_pull", run_id=client.run_id))
    except _StoreFailed:
        return _STORE_FAILED()
    if not (isinstance(bvn, str) and re.fullmatch(r"\d{11}", bvn)):
        # Not "not_found": policy treats that code from a paid tool as possibly billed, and
        # nothing was pulled here.
        return _err("No verified identity is on file for this subscriber", code="no_identity", retryable=False)
    try:
        out = await handle_credit_tool(_BUREAU_TOOL[bureau], {"bvn": bvn})     # the BVN's only use
    finally:
        bvn = ""                                                                 # noqa: F841
    if out.get("error"):
        return out                       # execute_tool decides what is billed and what the caller sees
    facts = _map_bureau_facts(out, bureau)
    if facts is None:                    # key NAMES only, never values: enough to extend the mapper
        logger.warning("Bureau %s payload not recognised; top-level keys: %s", bureau, sorted(map(str, out))[:20])
        return _err("The bureau response could not be read", code="unrecognised_payload", retryable=False)
    saved = True
    try:
        await _io(snaps.save_snapshot(client.subscriber_handle, bureau, facts, out))
    except _StoreFailed:
        saved = False
        logger.error("SNAPSHOT NOT SAVED: subscriber %s bureau %s, run %s. The pull was paid; "
                     "the report survives only in the upstream cache for a few minutes.",
                     mask(client.subscriber_handle), bureau, client.run_id)
    return {**facts, "snapshot_saved": saved}


async def _propose_pause(args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    expected = _day(args.get("expected_next_debit_date"))
    if expected is None:
        return _err("expected_next_debit_date must be YYYY-MM-DD", code="invalid_input", retryable=False)
    repayments, bad = _gate(client, "repayments", "The repayment store")
    if bad:
        return bad
    controller = get_store("mandates")
    if controller is None:
        return _err("The mandate controller is not configured", code="not_configured", retryable=False)
    try:
        s = await _io(repayments.schedule(client.subscriber_handle))
    except _StoreFailed:
        return _STORE_FAILED()
    if not isinstance(s, dict):
        return _not_found("repayment mandate")
    status = _pick(s.get("mandate_status"), MANDATE_STATUSES, "unknown")
    if status != "active":
        return _err(f"Collections cannot be paused: the mandate is {status}", code="invalid_state", retryable=False)
    if _day(s.get("next_debit_date")) != expected:
        # The person approved what the app showed; the terms have moved since.
        return _err("The repayment terms changed after they were shown; ask the person again",
                    code="terms_changed", retryable=False)
    who = hashlib.sha256(client.subscriber_handle.encode()).hexdigest()[:20]
    try:
        done = await _io(controller.pause(client.subscriber_handle, run_id=client.run_id,
                                          idempotency_key=f"pause:{who}:{client.run_id}"))
    except _StoreFailed:
        return _STORE_FAILED()
    paused = isinstance(done, dict) and _pick(done.get("mandate_status"), MANDATE_STATUSES, "unknown") == "paused"
    logger.info("Pause %s: subscriber %s run %s", "done" if paused else "NOT confirmed",
                mask(client.subscriber_handle), client.run_id)
    if not paused:
        return _err("The pause was not confirmed by the provider", code="upstream_error", retryable=True)
    return {"mandate_status": "paused", "paused": True}


_HANDLERS: dict[str, Callable[[dict[str, Any], ClientContext], Awaitable[dict[str, Any]]]] = {
    "subscriber.get_cycle_context": _cycle_context,
    "credit.pull_score": _paid_pull,
    "credit.request_refresh": _paid_pull,
    "repayment.propose_pause": _propose_pause,
    "credit.get_snapshot_diff": _snapshot_diff,
    "credit.get_answer_pack": _answer_pack,
    "knowledge.search": _knowledge_search,
    "repayment.get_schedule": _repayment_schedule,
    "repayment.get_collection_log": _collection_log,
    "recommendation.get_history": _rec_history,
    "recommendation.create_draft": _create_draft,
}


async def handle_agent_tool(name: str, args: dict[str, Any], client: ClientContext) -> dict[str, Any]:
    handler = _HANDLERS.get(name)
    if handler is None:
        return _err(f"Unknown tool: {name}", code="unknown_tool", retryable=False)
    return await handler(args, client)