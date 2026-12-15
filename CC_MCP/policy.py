"""Authorisation, stop switches, audit sink, consent ledger, paid-call quota / pull ledger / idempotency, confirmation tokens.

Part of the CreditChek MCP server package (split from the original single-file mcp.py).
See __init__.py for the environment variables.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import asyncpg
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Protocol
import jwt  
from fastapi import Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

from .agent_tools import CONFIRMED_TOOLS, PAID_AGENT_TOOLS, TOOL_ALIASES, UNATTENDED_PAID_TOOLS
from .auth import router

from .auth import (
    ClientContext,
    ClientType,
    OAUTH_SIGNING_ALG,
    TOOL_SCOPE,
    _NO_STORE,
    _OAUTH_ID_RE,
    _TRACE,
    _bearer_challenge,
    _enforce_rate_limit,
    enforce_rate_limit,
    _is_live,
    _shared_redis,
    shared_state_enabled,
    _env_bool,
    _env_int,
    _expected_audience,
    _keyring,
    _oauth_issuer,
    _peek_header,
    _resource_uri,
    _token_audit,
    require_client,
)
from .tools import (
    TOOL_INDEX,
    _norm_key,
    _validate_args,
)

# ── POLICY (deny by default; one decision point for every door) ──────────────
#
# authorize() is a plain function from (ClientContext, tool, arguments) to a
# Decision, evaluated in order, first failure denies. It reads only ClientContext,
# so real OAuth later changes who fills the context, not this code. The shape
# (input in, allow/deny + reason out) is what a policy engine would also take.
#
# Checks today:   1 stop switches   2 token not expired   3 audience
#                 4 environment     5 tenant catalogue    6 token scopes
#                 7 subject binding (CreditCliq agents)
# Consent and quota need I/O, so they are second gates right after this one
# (see CONSENT and PAID CALLS).


class Decision(BaseModel):
    allow: bool
    code: Optional[str] = None
    reason: str = ""
    checks: list[str] = Field(default_factory=list)   # checks passed, for the audit trail






# -- stop switches ------------------------------------------------------------
# Keys: "global", "tenant:<id>", "client:<id>", "type:<client_type>", "tool:<name>".
# Sources, merged on every call: set_stop() (this process), MCP_STOP (comma list)
# and MCP_STOP_FILE (one key per line, "# reason" allowed). The file is the way to
# stop ALL workers on a host without a restart; edit it and the next call obeys.
# Not yet shared across hosts: that is the Redis step.

_stops: dict[str, str] = {}
_stop_file_cache: dict[str, Any] = {"sig": None, "data": {}}


def set_stop(key: str, reason: str = "") -> None:
    _stops[key.strip().lower()] = reason


def clear_stop(key: str) -> None:
    _stops.pop(key.strip().lower(), None)


def clear_all_stops() -> None:
    _stops.clear()


def _stop_file_unreadable(path: str) -> dict[str, str]:
    """The file is there (or its folder is) but cannot be read, so we cannot know
    what it says. The policy never fails open: stop everything until it is readable.
    MCP_STOP_FILE_FAIL_OPEN=true restores the old behaviour for a rollout."""
    if _env_bool("MCP_STOP_FILE_FAIL_OPEN", False):
        logger.error("MCP_STOP_FILE cannot be read: stop switches in it are NOT applied (fail-open is on)")
        return {}
    logger.error("MCP_STOP_FILE cannot be read: failing CLOSED, every call is stopped until it is readable")
    return {"global": "stop file unreadable"}


def _stops_from_file() -> dict[str, str]:
    path = os.getenv("MCP_STOP_FILE")
    if not path:
        return {}
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return {}                      # no file = nothing stopped
    except OSError:
        return _stop_file_unreadable(path)
    sig = (path, st.st_mtime_ns, st.st_size)
    if _stop_file_cache["sig"] == sig:
        return _stop_file_cache["data"]
    data: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                body, _, why = line.partition("#")
                key = body.strip().lower()
                if key:
                    data[key] = why.strip()
    except OSError:
        return _stop_file_unreadable(path)
    _stop_file_cache.update(sig=sig, data=data)
    return data


# Shared switches (MCP_STATE_BACKEND=redis): one Redis hash, read by every worker at most once per
# MCP_STOP_REFRESH_MS (default 1000), so "stop all agents" takes effect everywhere within about a
# second and needs no release. Set and clear them with POST /mcp/admin/stops (audited). FAIL CLOSED:
# if the hash has not been read successfully for MCP_STOP_MAX_STALE_SECONDS (default 10), every
# call except trusted in-process (INTERNAL) code is stopped, because we cannot know what is switched
# off. MCP_STOP_STORE_FAIL_OPEN=true turns that off for a rollout.
_STOP_HASH = "mcp:stops"
_STOP_KEY_RE = re.compile(r"^(global|(tenant|client|type|tool):[A-Za-z0-9._:-]{1,128})$")
_shared_stops: dict[str, Any] = {"data": {}, "ok_at": None, "next": 0.0}


async def refresh_stops(force: bool = False) -> None:
    """Read the shared switches into this worker's cache. Never raises."""
    if not shared_state_enabled():
        return
    now = time.monotonic()
    if not force and now < _shared_stops["next"]:
        return
    _shared_stops["next"] = now + _env_int("MCP_STOP_REFRESH_MS", 1000) / 1000
    try:
        raw = await asyncio.wait_for(_shared_redis().hgetall(_STOP_HASH),
                                     _env_int("MCP_STOP_TIMEOUT_MS", 500) / 1000)
        _shared_stops["data"] = {str(k).lower(): str(v) for k, v in raw.items()}
        _shared_stops["ok_at"] = time.monotonic()
    except Exception as e:
        logger.error("Stop-switch store unavailable: %s", type(e).__name__)


def _stop_store_unreachable() -> bool:
    if not shared_state_enabled() or _env_bool("MCP_STOP_STORE_FAIL_OPEN", False):
        return False
    ok_at = _shared_stops["ok_at"]
    return ok_at is None or time.monotonic() - ok_at > _env_int("MCP_STOP_MAX_STALE_SECONDS", 10)


def active_stops() -> dict[str, str]:
    env = {k.strip().lower(): "env" for k in os.getenv("MCP_STOP", "").split(",") if k.strip()}
    return {**env, **_shared_stops["data"], **_stops_from_file(), **_stops}


def _active_stop(client: ClientContext, tool_name: str) -> Optional[str]:
    if client.client_type is not ClientType.INTERNAL and _stop_store_unreachable():
        return "stop_store_unreachable"
    stops = active_stops()
    if not stops:
        return None
    for key in ("global", f"tenant:{client.tenant_id}", f"client:{client.client_id}",
                f"type:{client.client_type.value}", f"tool:{tool_name}"):
        if key.lower() in stops:
            return key
    return None


# -- tenant catalogue and scopes ----------------------------------------------
# CreditCliq agents read facts about ONE consenting subscriber, chosen by the token,
# never by the agent. Only tools whose subject comes from the token qualify: the
# agent_tools.py set, and the income insight read under the agents' name
# (income.get_insight_summary, an alias of income_get_insight). The raw bureau, KYC and
# mandate tools take a BVN or a mandate id as an argument, so an agent could name
# someone else; they stay closed to agents. MCP_CREDITCLIQ_TOOLS adds tools to the
# catalogue, but the subject-binding check still blocks any tool call that names a subject.
_CREDITCLIQ_DEFAULT_TOOLS = frozenset({
    "income.get_insight_summary",      # the agents' name; income_get_insight stays for other client types
    # agent_tools.py: no subject argument, the subscriber comes from the token
    "subscriber.get_cycle_context", "credit.pull_score", "credit.request_refresh", "repayment.propose_pause",
    "credit.get_snapshot_diff", "credit.get_answer_pack",
    "knowledge.search", "repayment.get_schedule", "repayment.get_collection_log",
    "recommendation.get_history", "recommendation.create_draft",
})
# Argument names (case/punctuation-insensitive) that point at a person or record.
_SUBJECT_ARGS = frozenset({
    "bvn", "nin", "mandateid", "accountnumber", "passportnumber", "driverslicense",
    "rcnumber", "customerdata", "subjectdata", "companyname", "firstname", "lastname",
    "fullname", "dob", "phone", "email", "subscriberhandle", "subscriberid",
    "borrowerid", "customerid",
})


def _creditcliq_tools() -> frozenset[str]:
    extra = {t.strip() for t in os.getenv("MCP_CREDITCLIQ_TOOLS", "").split(",") if t.strip()}
    return _CREDITCLIQ_DEFAULT_TOOLS | extra


def _catalogue_allows(client: ClientContext, tool_name: str) -> bool:
    if client.client_type is ClientType.CREDITCLIQ_AGENT:
        if tool_name not in _creditcliq_tools():
            return False
        # The agent's own tool list (its registry entry, signed into the token) narrows the
        # tenant catalogue, so one agent's scope can never reach another agent's tool.
        if client.tools is not None and tool_name not in client.tools:
            return False
        # A paid tool that runs with no person confirming is never reachable by scope alone:
        # the agent's registry entry must NAME it.
        if tool_name in UNATTENDED_PAID_TOOLS and client.tools is None:
            return False
        return True
    if client.client_type in (ClientType.CODING_AGENT, ClientType.APP_BACKEND):
        return False
    return True      # hosted agents, staff, internal: the token's scopes narrow it


def _wildcard_ok(client: ClientContext) -> bool:
    """"*" means every tool. The architecture allows no wildcard scopes: it is
    honoured for trusted internal code and staff, and for legacy hosted tokens only
    when MCP_ALLOW_WILDCARD_SCOPES=true (off by default since the cutover)."""
    if client.client_type in (ClientType.INTERNAL, ClientType.STAFF):
        return True
    if client.client_type is ClientType.HOSTED_AGENT:
        return _env_bool("MCP_ALLOW_WILDCARD_SCOPES", False)
    return False


def _scope_allows(client: ClientContext, tool_name: str) -> bool:
    required = TOOL_SCOPE.get(tool_name)
    if client.client_type is ClientType.INTERNAL:
        return True
    if required is None:
        return False          # a tool nobody mapped to a scope is closed to every token
    return (required in client.scopes or tool_name in client.scopes     # tool names: legacy tokens
            or ("*" in client.scopes and _wildcard_ok(client)))


def tool_visible(client: ClientContext, tool_name: str) -> bool:
    """What tools/list shows and what the HTTP guard lets through."""
    return _catalogue_allows(client, tool_name) and _scope_allows(client, tool_name)


def authorize(client: ClientContext, tool_name: str, arguments: Any) -> Decision:
    passed: list[str] = []

    def deny(code: str, reason: str) -> Decision:
        return Decision(allow=False, code=code, reason=reason, checks=list(passed))

    if _active_stop(client, tool_name):
        return deny("stopped", "Calls are paused by an operator")
    passed.append("stop_switch")

    exp = client.expires_at if client.expires_at.tzinfo else client.expires_at.replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) >= exp:
        return deny("token_expired", "The token has expired")
    passed.append("not_expired")

    if client.audience != _expected_audience():
        return deny("wrong_audience", "The token was issued for a different server")
    passed.append("audience")

    if client.client_type is ClientType.CODING_AGENT:
        # Sandbox data, docs and schemas only, and no sandbox data exists yet.
        return deny("sandbox_only",
                    "Coding agents have no live access and sandbox data is not available yet")
    if client.environment == "sandbox":
        return deny("sandbox_only", "Sandbox data is not available yet")
    passed.append("environment")

    if not _catalogue_allows(client, tool_name):
        return deny("not_in_catalogue", "This tool is not available to this client")
    passed.append("catalogue")

    if not _scope_allows(client, tool_name):
        return deny("scope_denied", "The token does not include this tool")
    passed.append("scope")

    if client.bureaus is not None:
        # The plan's bureau list. A call that names no bureau reads the subscriber's primary one,
        # so the app backend must put the primary bureau in `bureaus` when it grants the run.
        named = arguments.get("bureau") if isinstance(arguments, dict) else None
        if named is not None and not (isinstance(named, str) and named.strip().upper() in client.bureaus):
            return deny("bureau_not_in_plan", "This subscriber's plan does not include that bureau")
        passed.append("plan_bureaus")

    if client.client_type is ClientType.CREDITCLIQ_AGENT:
        if not client.subscriber_handle or not client.run_id:
            return deny("no_subscriber", "This token is not bound to one subscriber and one run")
        named = isinstance(arguments, dict) and any(_norm_key(k) in _SUBJECT_ARGS for k in arguments)
        if named:
            return deny("subject_not_allowed",
                        "Agents cannot name the subject of a call; it comes from the token")
        passed.append("subject_binding")

    return Decision(allow=True, checks=passed)


# ── AUDIT (one event per call, allowed or denied; keys, never values) ────────
#
# Fields follow the architecture's list: client, user (subscriber handle), tool,
# policy result, consent id (when needed), units charged, latency. Argument
# VALUES are never recorded, only the names of the arguments that were sent.
# Sink: set_audit_sink(fn) for a database writer; otherwise one JSON line is
# appended to MCP_AUDIT_FILE, or logged when that is unset. A failing sink never
# fails the call.

_audit_sink: Optional[Callable[[dict[str, Any]], None]] = None
_audit_lock = threading.Lock()


def _current_audit_sink() -> Optional[Callable[[dict[str, Any]], None]]:
    return _audit_sink


def set_audit_sink(sink: Optional[Callable[[dict[str, Any]], None]]) -> None:
    global _audit_sink
    _audit_sink = sink


# ── AUDIT: POSTGRESQL SINK ───────────────────────────────────────────────────
#
# "Decision and audit logs in PostgreSQL" (architecture). Set AUDIT_DATABASE_URL and
# every audit event (tool calls, denials, token and confirmation issuance, legacy-token
# use) is written to the table in audit_log.sql. Nothing else changes: _emit_audit is
# still the single choke point, and a failing sink never fails a call.
#
# Why a writer thread: _emit_audit is synchronous and runs on the request path, from any
# event loop or thread. The sink only enqueues (never blocks); one background thread with
# its own event loop batches the inserts. If the database is slow or down, events are
# SPILLED, not lost and not waited for: appended as JSON lines to MCP_AUDIT_SPILL_FILE
# (else MCP_AUDIT_FILE, else the log as "AUDIT-SPILL"), counted in /mcp/metrics ("audit")
# and replayable with replay_spill(). Every event has an event_id and the insert is
# ON CONFLICT DO NOTHING, so retries and replays never duplicate a row. A row the database
# rejects (a value out of range) is isolated and spilled; it cannot block the rest.
#
# The database role needs INSERT only (audit_log.sql): it cannot read or change history.
# The table refuses UPDATE, and DELETE unless the session sets mcp.audit_retention = 'on'
# (for a retention job). Argument values are never in an event (only argument names), and
# the sink adds nothing to that. Events over 16 KB are stored as a stub, not dropped.
#
# Environment
# -----------
# AUDIT_DATABASE_URL          postgresql://... (needs `pip install asyncpg`); enables the sink
# MCP_AUDIT_TABLE             table name                              (default mcp_audit_events)
# MCP_AUDIT_AUTO_SCHEMA       create the table on start-up            (default false; use a DBA
#                             migration with an INSERT-only role in production)
# MCP_AUDIT_QUEUE_SIZE        events held in memory before spilling   (default 10000)
# MCP_AUDIT_BATCH_SIZE        rows per insert                         (default 200)
# MCP_AUDIT_FLUSH_SECONDS     longest an event waits for a batch      (default 1.0)
# MCP_AUDIT_DOWN_SECONDS      after a failed batch, spill straight to the file for this long
#                             instead of retrying every batch         (default 5)
# MCP_AUDIT_POOL_MAX          connections for the writer              (default 2)
# MCP_AUDIT_SPILL_FILE        where spilled events go                 (default MCP_AUDIT_FILE)

import queue as _queue

_AUDIT_COLUMNS = (
    "event_id", "ts", "event_type", "request_id", "trace_id", "span_id", "parent_span_id",
    "client_id", "client_type", "tenant_id", "environment", "subscriber_handle", "run_id", "tool",
    "allowed", "decision_code", "success", "error_code", "latency_ms", "units",
    "consent_id", "confirmed_by", "confirmation_id", "payload",
)

AUDIT_SCHEMA_SQL = """\
-- Append-only audit log for the MCP server (one row per audit event).
-- Run as the table owner. The server's own role needs INSERT only.
CREATE TABLE IF NOT EXISTS {table} (
    event_id          uuid PRIMARY KEY,
    ts                timestamptz NOT NULL,
    ingested_at       timestamptz NOT NULL DEFAULT now(),
    event_type        text NOT NULL,
    request_id        text,
    trace_id          text,
    span_id           text,
    parent_span_id    text,
    client_id         text,
    client_type       text,
    tenant_id         text,
    environment       text,
    subscriber_handle text,
    run_id            text,
    tool              text,
    allowed           boolean,
    decision_code     text,
    success           boolean,
    error_code        text,
    latency_ms        real,
    units             integer,
    consent_id        text,
    confirmed_by      text,
    confirmation_id   text,
    payload           jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS {table}_ts_brin     ON {table} USING brin (ts);
CREATE INDEX IF NOT EXISTS {table}_tenant_ts   ON {table} (tenant_id, ts DESC);
CREATE INDEX IF NOT EXISTS {table}_client_ts   ON {table} (client_id, ts DESC);
CREATE INDEX IF NOT EXISTS {table}_type_ts     ON {table} (event_type, ts DESC);
CREATE INDEX IF NOT EXISTS {table}_subscriber  ON {table} (subscriber_handle, ts DESC) WHERE subscriber_handle IS NOT NULL;
CREATE INDEX IF NOT EXISTS {table}_trace       ON {table} (trace_id) WHERE trace_id IS NOT NULL;

-- History cannot be edited. Deleting is for a retention job only:
--   BEGIN; SET LOCAL mcp.audit_retention = 'on'; DELETE FROM {table} WHERE ts < now() - interval '...'; COMMIT;
CREATE OR REPLACE FUNCTION {table}_guard() RETURNS trigger AS $fn$
BEGIN
    IF TG_OP = 'UPDATE' THEN
        RAISE EXCEPTION '{table} is append-only';
    END IF;
    IF TG_OP = 'DELETE' AND coalesce(current_setting('mcp.audit_retention', true), '') <> 'on' THEN
        RAISE EXCEPTION '{table} rows may be deleted only by a retention job';
    END IF;
    RETURN OLD;
END;
$fn$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS {table}_guard ON {table};
CREATE TRIGGER {table}_guard BEFORE UPDATE OR DELETE ON {table}
    FOR EACH ROW EXECUTE FUNCTION {table}_guard();

-- The server connects as a role that can only append:
--   CREATE ROLE mcp_audit_writer LOGIN PASSWORD '...';
--   GRANT INSERT ON {table} TO mcp_audit_writer;
"""

_AUDIT_TABLE_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_AUDIT_PAYLOAD_MAX = 16384


def audit_schema_sql(table: str = "mcp_audit_events") -> str:
    if not _AUDIT_TABLE_RE.match(table):
        raise ValueError("table name must be lower-case letters, digits and underscores")
    return AUDIT_SCHEMA_SQL.replace("{table}", table)


def _audit_row(event: dict[str, Any]) -> tuple[Any, ...]:
    """One audit event as the row of _AUDIT_COLUMNS. Raises only for events that cannot be a row."""
    def s(value: Any, limit: int = 200) -> Optional[str]:
        return None if value is None else str(value)[:limit].replace("\x00", "\ufffd")

    decision = event.get("decision") if isinstance(event.get("decision"), dict) else {}
    outcome = event.get("outcome") if isinstance(event.get("outcome"), dict) else {}
    try:
        ts = datetime.fromisoformat(str(event.get("ts")))
    except ValueError:
        ts = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    try:
        event_id = str(uuid.UUID(str(event.get("event_id"))))
    except ValueError:
        event_id = str(uuid.uuid4())

    def number(value: Any, kind: type) -> Any:
        try:
            return None if value is None else kind(value)
        except (TypeError, ValueError):
            return None

    payload = json.dumps(event, default=str, separators=(",", ":")).replace("\\u0000", "\\ufffd")
    if len(payload) > _AUDIT_PAYLOAD_MAX:
        payload = json.dumps({"truncated": True, "bytes": len(payload), "event_id": event_id,
                              "event": s(event.get("event")), "tool": s(event.get("tool"))})
    allow = decision.get("allow")
    success = outcome.get("success")
    return (
        event_id, ts, s(event.get("event")) or "tool.call", s(event.get("request_id")),
        s(event.get("trace_id")), s(event.get("span_id")), s(event.get("parent_span_id")),
        s(event.get("client_id")), s(event.get("client_type")), s(event.get("tenant_id")),
        s(event.get("environment")), s(event.get("subscriber_handle")), s(event.get("run_id")),
        s(event.get("tool")),
        allow if isinstance(allow, bool) else None, s(decision.get("code")),
        success if isinstance(success, bool) else None,
        s(outcome.get("error_code") or event.get("reason")),
        number(event.get("latency_ms"), float), number(event.get("units"), int),
        s(event.get("consent_id")), s(event.get("confirmed_by")), s(event.get("confirmation_id")),
        payload,
    )


class _AuditDbDown(Exception):
    """The database could not be reached or answered with a server-side failure."""


class _AuditBadRows(Exception):
    """The database rejected the data in the batch, not the connection."""


class PostgresAuditSink:
    """Callable audit sink: sink(event) enqueues and returns at once. See the section above."""

    def __init__(
        self, dsn: Optional[str] = None, *, table: Optional[str] = None, queue_size: Optional[int] = None,
        batch_size: Optional[int] = None, flush_seconds: Optional[float] = None,
        spill_path: Optional[str] = None, auto_schema: Optional[bool] = None, autostart: bool = True,
    ) -> None:

        self._dsn = dsn or os.getenv("AUDIT_DATABASE_URL")
        if not self._dsn:
            raise ValueError("AUDIT_DATABASE_URL is not set")
        self._table = table or os.getenv("MCP_AUDIT_TABLE", "mcp_audit_events")
        if not _AUDIT_TABLE_RE.match(self._table):
            raise ValueError("MCP_AUDIT_TABLE must be lower-case letters, digits and underscores")
        cols = ", ".join(_AUDIT_COLUMNS)
        marks = ", ".join(f"${i}" for i in range(1, len(_AUDIT_COLUMNS)))
        self._insert_sql = (f"INSERT INTO {self._table} ({cols}) VALUES ({marks}, ${len(_AUDIT_COLUMNS)}::jsonb) "
                            "ON CONFLICT DO NOTHING")      # no conflict target: naming one needs SELECT, and the role has INSERT only
        self._q: _queue.Queue = _queue.Queue(maxsize=queue_size or _env_int("MCP_AUDIT_QUEUE_SIZE", 10000))
        self._batch_size = batch_size or _env_int("MCP_AUDIT_BATCH_SIZE", 200)
        self._flush_seconds = flush_seconds or float(os.getenv("MCP_AUDIT_FLUSH_SECONDS", "1.0"))
        self._down_seconds = float(os.getenv("MCP_AUDIT_DOWN_SECONDS", "5"))
        self._spill_path = spill_path or os.getenv("MCP_AUDIT_SPILL_FILE") or os.getenv("MCP_AUDIT_FILE")
        self._auto_schema = _env_bool("MCP_AUDIT_AUTO_SCHEMA", False) if auto_schema is None else auto_schema
        self._lock = threading.Lock()
        self._spill_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._pool: Any = None
        self._down_until = 0.0
        self._stats: dict[str, Any] = {"queued": 0, "written": 0, "spilled": 0, "dropped": 0,
                                       "retries": 0, "isolated_rows": 0, "last_error": None}
        if autostart:
            self._start()

    # -- producer side (any thread, any loop; never blocks) --------------------------------

    def __call__(self, event: dict[str, Any]) -> None:
        if self._stop.is_set():
            self._spill([event], "closed")
            return
        self._start()
        try:
            self._q.put_nowait(event)
            self._bump("queued")
        except _queue.Full:
            self._spill([event], "queue_full")

    def _start(self) -> None:
        if self._thread is not None:
            return
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="mcp-audit-writer", daemon=True)
                self._thread.start()

    def _bump(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._stats[key] += n

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait until every queued event has been written or spilled."""
        deadline = time.monotonic() + timeout
        while self._q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.01)
        return self._q.unfinished_tasks == 0

    def close(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
        out["queue_depth"] = self._q.qsize()
        out["healthy"] = time.monotonic() >= self._down_until
        return out

    # -- spill -------------------------------------------------------------------------------

    def _spill(self, events: list[dict[str, Any]], reason: str) -> None:
        for event in events:
            line = json.dumps(event, default=str, separators=(",", ":"))
            try:
                if self._spill_path:
                    with self._spill_lock, open(self._spill_path, "a", encoding="utf-8") as f:
                        f.write(line + "\n")
                else:
                    logger.error("AUDIT-SPILL %s", line)
                self._bump("spilled")
            except Exception:
                self._bump("dropped")
                logger.critical("Audit event LOST (database %s, spill failed)", reason)

    # -- writer thread ---------------------------------------------------------------------------

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            while True:
                batch = self._collect()
                if batch is None:
                    break
                if batch:
                    self._process(batch)
        finally:
            try:
                if self._pool is not None:
                    self._loop.run_until_complete(self._pool.close())
            except Exception:
                pass
            self._loop.close()

    def _collect(self) -> Optional[list[dict[str, Any]]]:
        try:
            batch = [self._q.get(timeout=self._flush_seconds)]
        except _queue.Empty:
            return None if self._stop.is_set() else []
        while len(batch) < self._batch_size:
            try:
                batch.append(self._q.get_nowait())
            except _queue.Empty:
                break
        return batch

    def _process(self, events: list[dict[str, Any]]) -> None:
        try:
            good: list[dict[str, Any]] = []
            rows: list[tuple[Any, ...]] = []
            for event in events:
                try:
                    rows.append(_audit_row(event))
                    good.append(event)
                except Exception:
                    self._spill([event], "unrecordable")
            if rows:
                self._write(good, rows)
        finally:
            for _ in events:
                self._q.task_done()

    async def _ensure_pool(self) -> Any:
        if self._pool is None:
            try:
                self._pool = await _make_pg_pool_sized(self._dsn, _env_int("MCP_AUDIT_POOL_MAX", 2))
                if self._auto_schema:
                    async with self._pool.acquire() as conn:
                        await conn.execute(audit_schema_sql(self._table))
            except Exception as e:
                self._pool = None
                raise _AuditDbDown(type(e).__name__) from None
        return self._pool

    async def _insert_many(self, rows: list[tuple[Any, ...]]) -> None:
        pool = await self._ensure_pool()
        try:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.executemany(self._insert_sql, rows)
        except Exception as e:
            raise (_AuditBadRows(type(e).__name__) if _is_data_error(e) else _AuditDbDown(type(e).__name__)) from None

    async def _insert_each(self, rows: list[tuple[Any, ...]]) -> list[int]:
        """Row by row, to find the ones the database rejects. Returns their indexes."""
        pool = await self._ensure_pool()
        bad: list[int] = []
        async with pool.acquire() as conn:
            for i, row in enumerate(rows):
                try:
                    await conn.execute(self._insert_sql, *row)
                except Exception as e:
                    if not _is_data_error(e):
                        raise _AuditDbDown(type(e).__name__) from None
                    bad.append(i)
        return bad

    def _write(self, events: list[dict[str, Any]], rows: list[tuple[Any, ...]]) -> None:
        assert self._loop is not None
        if time.monotonic() < self._down_until:
            self._spill(events, "down")
            return
        last = "unknown"
        for attempt in range(3):
            try:
                try:
                    self._loop.run_until_complete(self._insert_many(rows))
                except _AuditBadRows:
                    bad = self._loop.run_until_complete(self._insert_each(rows))
                    self._bump("isolated_rows", len(bad))
                    self._spill([events[i] for i in bad], "rejected")
                    self._bump("written", len(rows) - len(bad))
                else:
                    self._bump("written", len(rows))
                with self._lock:
                    self._stats["last_error"] = None
                return
            except _AuditDbDown as e:
                last = str(e)
                self._bump("retries")
                if attempt < 2:
                    time.sleep(0.2 * (attempt + 1))
        with self._lock:
            self._stats["last_error"] = last          # the exception type only, never the DSN
        self._down_until = time.monotonic() + self._down_seconds
        logger.error("Audit database unavailable (%s): spilling %d events", last, len(events))
        self._spill(events, "down")


async def _make_pg_pool_sized(dsn: Optional[str], size: int) -> Any:
    return await asyncpg.create_pool(dsn, min_size=1, max_size=size, timeout=2.0, command_timeout=5.0)


def _is_data_error(e: Exception) -> bool:
    """The database refused the DATA (range, type, constraint), as opposed to the connection."""
    try:
        import asyncpg
    except ImportError:
        return False
    if isinstance(e, (asyncpg.DataError, UnicodeError, ValueError, OverflowError)):
        return True
    code = getattr(e, "sqlstate", None) or ""
    return isinstance(e, asyncpg.PostgresError) and code[:2] in ("22", "23")


def replay_spill(path: str, dsn: Optional[str] = None, table: Optional[str] = None) -> dict[str, int]:
    """Insert events from a spill file (JSON lines). Safe to run twice: rows already present are
    skipped by event_id. Returns counts; delete the file yourself once failed is 0."""
    sink = PostgresAuditSink(dsn, table=table, autostart=False)
    rows: list[tuple[Any, ...]] = []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "AUDIT-SPILL" in line[:40]:
                continue
            try:
                rows.append(_audit_row(json.loads(line)))
            except Exception:
                skipped += 1

    async def run() -> list[int]:
        sink._pool = await _make_pg_pool_sized(sink._dsn, 1)
        try:
            bad: list[int] = []
            for start in range(0, len(rows), 500):
                chunk = rows[start:start + 500]
                try:
                    async with sink._pool.acquire() as conn:
                        async with conn.transaction():
                            await conn.executemany(sink._insert_sql, chunk)
                except Exception as e:
                    if not _is_data_error(e):
                        raise
                    bad.extend(start + i for i in await sink._insert_each(chunk))
            return bad
        finally:
            await sink._pool.close()

    bad = asyncio.run(run())
    return {"read": len(rows) + skipped, "inserted_or_present": len(rows) - len(bad), "failed": len(bad) + skipped}


_audit_autostart_lock = threading.Lock()
_audit_autostart_failed = False


def _autostart_audit_sink() -> None:
    """Enable the Postgres sink the first time an event is emitted with AUDIT_DATABASE_URL set."""
    global _audit_autostart_failed
    with _audit_autostart_lock:
        if _audit_sink is not None or _audit_autostart_failed:
            return
        try:
            import atexit
            sink = PostgresAuditSink()
            set_audit_sink(sink)
            atexit.register(sink.close)
        except Exception as e:
            _audit_autostart_failed = True
            logger.error("AUDIT_DATABASE_URL is set but the Postgres audit sink could not start (%s); "
                         "falling back to MCP_AUDIT_FILE or the log", type(e).__name__)


def _emit_audit(event: dict[str, Any]) -> None:
    event.setdefault("ts", datetime.now(timezone.utc).isoformat())
    event.setdefault("event_id", uuid.uuid4().hex)           # makes inserts and replays idempotent
    if _audit_sink is None and os.getenv("AUDIT_DATABASE_URL") and not _audit_autostart_failed:
        _autostart_audit_sink()
    trace = _TRACE.get()
    if trace is not None:
        event.setdefault("trace_id", trace.trace_id)
        event.setdefault("span_id", trace.span_id)
        if trace.parent_span_id:
            event.setdefault("parent_span_id", trace.parent_span_id)
    try:
        if _audit_sink is not None:
            _audit_sink(event)
            return
        line = json.dumps(event, default=str, separators=(",", ":"))
        path = os.getenv("MCP_AUDIT_FILE")
        if path:
            with _audit_lock, open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        else:
            logger.info("AUDIT %s", line)
    except Exception:
        logger.exception("Audit write failed")


def _audit_event(
    *, request_id: str, tool: str, client: ClientContext, arguments: Any,
    decision: Optional[Decision], ok: bool, code: Optional[str], retryable: bool,
    ms: float, redaction: Optional[dict[str, Any]] = None,
    consent_id: Optional[str] = None, extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    event = {
        "request_id": request_id,
        "tool": str(tool)[:100],
        "client_id": client.client_id,
        "client_type": client.client_type.value,
        "tenant_id": client.tenant_id,
        "environment": client.environment,
        "plan": client.plan,
        "subscriber_handle": client.subscriber_handle,
        "run_id": client.run_id,
        "argument_keys": sorted(str(k)[:60] for k in arguments) if isinstance(arguments, dict) else [],
        "decision": ({"allow": decision.allow, "code": decision.code, "checks": decision.checks}
                     if decision else None),
        "outcome": {"success": ok, "error_code": code, "retryable": retryable},
        "consent_id": consent_id,
        "latency_ms": round(ms, 1),
        "redaction": redaction,
    }
    event.update({k: v for k, v in (extra or {}).items() if v})   # units, replayed, ...
    return event


def _audit_http_denial(client: ClientContext, tools: list[str], code: str) -> None:
    """Denials raised by the HTTP guards before execute_tool runs."""
    for tool in tools:
        _emit_audit(_audit_event(
            request_id=uuid.uuid4().hex, tool=tool, client=client, arguments=None,
            decision=Decision(allow=False, code=code), ok=False, code=code,
            retryable=False, ms=0.0))


# ── CONSENT (second gate: it needs I/O, so it sits outside the pure authorize()) ─
#
# A call made on behalf of a subscriber (client.subscriber_handle is set) needs that
# subscriber's CURRENT consent for the tool's scope. The ledger is append-only in
# PostgreSQL (consent_ledger.sql). This server only READS it and never grants
# consent. Rules:
#   - no caching: a withdrawal must take effect on the very next call
#   - fails CLOSED: if the ledger cannot be reached, the call is refused
#   - calls with no subscriber bound (a lender's own customers, whose consent is the
#     lender's responsibility) are not gated here
# The consent id of the grant is stored in the audit event of the call.


class ConsentLedger(Protocol):
    async def active_consent(self, subscriber_id: str, scope: str) -> Optional[str]:
        """consent_id of the subscriber's current grant for this scope, else None.
        RAISE when the ledger cannot be checked; never return None for that."""
        ...


class ConsentDenied(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


# Proposed scope names; rename them to match the wording on the consent screen.
_CONSENT_SCOPES = (
    ("income_", "income_spending"),
    ("credit_", "bureau_report"),
    ("kyc_", "identity_verification"),
    ("recovapro_", "repayment_data"),
)


# Dotted agent tools name their consent explicitly (prefix matching would send
# credit.* to the paid-pull scope by accident). A tool absent from both this map and
# the prefix list needs no consent: knowledge.search holds no personal data, and
# subscriber.get_cycle_context is the operational check that runs before consent
# is asked for. Proposed names; align them with the consent screen. OPEN: the
# architecture wants identity_protection for the Guardian's diff reads and
# monthly_credit_review for recommendations; one scope per tool cannot express
# "depends on the playbook", so that needs a decision.
_TOOL_CONSENT: dict[str, Optional[str]] = {
    "income.get_insight_summary": "income_spending",         # same as income_get_insight (prefix rule below)
    "subscriber.get_cycle_context": None,
    "credit.pull_score": "bureau_report",
    "credit.request_refresh": "bureau_report",
    "repayment.propose_pause": "repayment_data",
    "credit.get_snapshot_diff": "bureau_report",
    "credit.get_answer_pack": "bureau_report",
    "knowledge.search": None,
    "repayment.get_schedule": "repayment_data",
    "repayment.get_collection_log": "repayment_data",
    "recommendation.get_history": "bureau_report",
    "recommendation.create_draft": "bureau_report",
}


def _consent_scope(tool_name: str) -> Optional[str]:
    if tool_name in _TOOL_CONSENT:
        return _TOOL_CONSENT[tool_name]
    return next((scope for prefix, scope in _CONSENT_SCOPES if tool_name.startswith(prefix)), None)


_consent_ledger: Optional[ConsentLedger] = None
_env_consent_ledger: Optional[ConsentLedger] = None


def set_consent_ledger(ledger: Optional[ConsentLedger]) -> None:
    global _consent_ledger
    _consent_ledger = ledger


def _get_consent_ledger() -> Optional[ConsentLedger]:
    """An explicitly set ledger, else Postgres when CONSENT_DATABASE_URL is set."""
    global _env_consent_ledger
    if _consent_ledger is not None:
        return _consent_ledger
    if os.getenv("CONSENT_DATABASE_URL"):
        if _env_consent_ledger is None:
            _env_consent_ledger = PostgresConsentLedger()
        return _env_consent_ledger
    return None


async def require_consent(subscriber_id: str, scope: str) -> str:
    """Returns the consent id, or raises ConsentDenied."""
    ledger = _get_consent_ledger()
    if ledger is None:
        raise ConsentDenied("not_configured", "The consent ledger is not configured")
    timeout = _env_int("MCP_CONSENT_TIMEOUT_MS", 1500) / 1000
    try:
        consent_id = await asyncio.wait_for(ledger.active_consent(subscriber_id, scope), timeout)
    except Exception as e:
        logger.error("Consent ledger unavailable: %s", type(e).__name__)
        raise ConsentDenied("consent_unavailable",
                            "Consent could not be verified, so the call was refused",
                            retryable=True)
    if not consent_id:
        raise ConsentDenied("consent_required",
                            "The subscriber has not given the consent this call needs")
    return str(consent_id)


class InMemoryConsentLedger:
    """Same semantics as the SQL ledger, for local development and tests."""

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []

    def grant(self, subscriber_id: str, scope: str, expires_at: Optional[datetime] = None) -> str:
        consent_id = str(uuid.uuid4())
        self._events.append({"subscriber_id": subscriber_id, "scope": scope, "action": "granted",
                             "expires_at": expires_at, "consent_id": consent_id})
        return consent_id

    def revoke(self, subscriber_id: str, scope: str) -> None:
        self._events.append({"subscriber_id": subscriber_id, "scope": scope, "action": "revoked",
                             "expires_at": None, "consent_id": str(uuid.uuid4())})

    async def active_consent(self, subscriber_id: str, scope: str) -> Optional[str]:
        for ev in reversed(self._events):
            if ev["subscriber_id"] == subscriber_id and ev["scope"] == scope:
                exp = ev["expires_at"]
                if ev["action"] != "granted" or (exp and datetime.now(timezone.utc) >= exp):
                    return None
                return ev["consent_id"]
        return None


async def _make_pg_pool(dsn: Optional[str], max_env: str) -> Any:
    return await asyncpg.create_pool(
        dsn, min_size=1, max_size=_env_int(max_env, 5), timeout=2.0, command_timeout=2.0)


class PostgresConsentLedger:
    """Reads consent_events (consent_ledger.sql). Connect with a SELECT-only role.
    DSN from the argument or CONSENT_DATABASE_URL; needs `pip install asyncpg`."""

    _SQL = ("select consent_id::text as consent_id, action, "
            "(expires_at is null or expires_at > now()) as live "
            "from consent_events where subscriber_id = $1 and scope = $2 "
            "order by event_id desc limit 1")

    def __init__(self, dsn: Optional[str] = None, pool: Any = None) -> None:
        self._dsn = dsn or os.getenv("CONSENT_DATABASE_URL")
        self._pool = pool
        self._lock: Optional[asyncio.Lock] = None

    async def _get_pool(self) -> Any:
        if self._pool is None:
            if self._lock is None:
                self._lock = asyncio.Lock()
            async with self._lock:
                if self._pool is None:
                    self._pool = await _make_pg_pool(self._dsn, "MCP_CONSENT_POOL_MAX")
        return self._pool

    async def active_consent(self, subscriber_id: str, scope: str) -> Optional[str]:
        pool = await self._get_pool()
        row = await pool.fetchrow(self._SQL, subscriber_id, scope)
        if row and row["action"] == "granted" and row["live"]:
            return row["consent_id"]
        return None

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


# ── PAID CALLS (quota, pull ledger, idempotency) ─────────────────────────────
#
# Bureau and KYC lookups cost money on every call. For those tools:
#   1. IDEMPOTENCY  a client may send an Idempotency-Key. The first call runs; a
#                   retry with the same key returns the stored result and pays
#                   nothing. Same key with different arguments is refused.
#   2. QUOTA        units are reserved atomically BEFORE the call against limits per
#                   run, per subscriber per day and per tenant per day. Over a limit
#                   the call is refused and nothing is spent.
#   3. LEDGER       after the call, the units actually charged are written to the
#                   append-only pull ledger (pull_ledger.sql). It is the record of
#                   spend; the counters are only a fast gate and can be rebuilt.
# Units are CALLS (one bureau pull = 1), so this works without prices; the ledger
# has a cost_ngn column for later. Trusted in-process code is recorded but never
# limited, and ignores idempotency keys. State that is lost (a Redis restart) can
# only make the system count too much or refuse, never spend more.
#
# Backends:  MCP_STATE_BACKEND=memory (default, per process: development and tests)
#            MCP_STATE_BACKEND=redis  (needs REDIS_URL; shared by every worker)
#            PULL_LEDGER_DATABASE_URL=postgresql://...  (else an in-memory ledger)
# Limits (units): defaults for CreditCliq agents below; MCP_QUOTA_RUN,
# MCP_QUOTA_SUBSCRIBER_DAY and MCP_QUOTA_TENANT_DAY set them for every client.
# MCP_PLAN_QUOTAS_JSON overrides the per-run and per-subscriber limits by the plan in the token.
# The numbers are placeholders until plans are decided.

_DEFAULT_QUOTAS: dict[ClientType, dict[str, int]] = {
    # tenant_day is a runaway-spend guard, not a plan limit: a daily cycle makes about one paid pull
    # per due subscriber, so set MCP_QUOTA_TENANT_DAY to the real subscriber base before go-live.
    ClientType.CREDITCLIQ_AGENT: {"run": 3, "subscriber_day": 5, "tenant_day": 5000},
}
_QUOTA_ENV = (("run", "MCP_QUOTA_RUN"), ("subscriber_day", "MCP_QUOTA_SUBSCRIBER_DAY"),
              ("tenant_day", "MCP_QUOTA_TENANT_DAY"))
_WAT = timezone(timedelta(hours=1))        # quota days follow Nigerian time
_IDEM_KEY = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
# Failures that may still have been billed by the provider. Everything else
# (unreachable, auth, forbidden, rate limited, 5xx) is "retryable: cannot double-bill".
_MAYBE_BILLED = frozenset({"timeout", "not_found", "rejected", "internal",
                           "unrecognised_payload"})     # the provider answered 200, so it billed
_BUREAU_JOBS = {"bvn": 3, "rc_number": 2}  # bureaus queried per subject field


def _paid_units(tool_name: str, arguments: dict[str, Any]) -> int:
    """Units a call can cost at most. 0 = free (mandate reads; income insights are
    treated as free until CreditChek confirms)."""
    if tool_name == "credit_intelligent_bureau_check":
        subject = arguments.get("subject_data")
        subject = subject if isinstance(subject, dict) else {}
        return sum(n for field, n in _BUREAU_JOBS.items() if subject.get(field))
    if tool_name in PAID_AGENT_TOOLS:      # dotted names are invisible to the prefix test below
        return 1
    return 1 if tool_name.startswith(("kyc_", "credit_")) else 0


def _charged_units(tool_name: str, out: dict[str, Any], reserved: int) -> int:
    if tool_name == "credit_intelligent_bureau_check" and not out.get("error"):
        billed = len(out.get("results") or []) + sum(
            1 for f in out.get("failed") or [] if f.get("code") in _MAYBE_BILLED)
        return min(billed, reserved)
    if out.get("error"):
        return reserved if out.get("code") in _MAYBE_BILLED else 0
    return reserved


@dataclass(frozen=True)
class _Counter:
    scope: str          # run | subscriber_day | tenant_day
    key: str
    limit: int
    ttl: int
    kind: str           # run | subscriber | tenant  (how the ledger sums it)
    subject_id: str
    since: datetime


def _plan_quota_overrides(plan: Optional[str]) -> dict[str, int]:
    """MCP_PLAN_QUOTAS_JSON: {"entry": {"run": 2, "subscriber_day": 2}, "top": {...}}. Only the
    per-run and per-subscriber limits can differ by plan, and each must be 1 or more (use scopes to
    switch a capability off). Raises ValueError when the entry for this plan is malformed."""
    raw = os.getenv("MCP_PLAN_QUOTAS_JSON", "").strip()
    if not raw or not plan:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("not an object")
    entry = data.get(plan)
    if entry is None:
        return {}
    if not isinstance(entry, dict):
        raise ValueError("bad plan entry")
    out: dict[str, int] = {}
    for key, value in entry.items():
        if key not in ("run", "subscriber_day") or isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("bad plan quota")
        out[key] = value
    return out


def _quota_counters(client: ClientContext) -> list[_Counter]:
    limits = dict(_DEFAULT_QUOTAS.get(client.client_type, {}))
    for scope, env in _QUOTA_ENV:
        value = _env_int(env, 0)
        if value > 0:
            limits[scope] = value
    limits.update(_plan_quota_overrides(client.plan))      # the subscriber's plan has the last word
    now = datetime.now(timezone.utc)
    day_start = now.astimezone(_WAT).replace(hour=0, minute=0, second=0, microsecond=0)
    day = day_start.strftime("%Y%m%d")
    out: list[_Counter] = []
    if "run" in limits and client.run_id:
        out.append(_Counter("run", f"quota:run:{client.run_id}", limits["run"], 86400,
                            "run", client.run_id, now - timedelta(hours=24)))
    if "subscriber_day" in limits and client.subscriber_handle:
        out.append(_Counter("subscriber_day", f"quota:sub:{client.subscriber_handle}:{day}",
                            limits["subscriber_day"], 2 * 86400, "subscriber",
                            client.subscriber_handle, day_start))
    if "tenant_day" in limits:
        out.append(_Counter("tenant_day", f"quota:tenant:{client.tenant_id}:{day}",
                            limits["tenant_day"], 2 * 86400, "tenant", client.tenant_id, day_start))
    return out


def _fingerprint(arguments: dict[str, Any]) -> str:
    """Keyed hash of the arguments, so a stored key never holds a guessable hash of a BVN."""
    secret = (os.getenv("BUSINESS_TOKEN_SECRET") or "mcp").encode()
    body = json.dumps(arguments, sort_keys=True, default=str).encode()
    return hmac.new(secret, body, hashlib.sha256).hexdigest()


# -- state backends: quota counters + idempotency records -----------------------


class StateStore(Protocol):
    async def reserve(self, counters: list[_Counter], units: int) -> Optional[str]:
        """Add units to EVERY counter or to none. Returns the scope that would
        overflow, else None."""
        ...

    async def release(self, counters: list[_Counter], units: int) -> None: ...

    async def begin(self, key: str, fingerprint: str) -> tuple[str, Optional[dict[str, Any]]]:
        """-> ("new", None) | ("replay", stored response) | ("in_progress", None)
        | ("mismatch", None)"""
        ...

    async def complete(self, key: str, fingerprint: str, response: dict[str, Any]) -> None: ...

    async def abandon(self, key: str) -> None: ...


class MemoryState:
    """Per process. Fine for development and tests; with several workers each has
    its own counters, so use the Redis backend in production."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, tuple[int, float]] = {}
        self._idem: dict[str, dict[str, Any]] = {}

    def _count(self, key: str, now: float) -> int:
        n, exp = self._counts.get(key, (0, 0.0))
        return 0 if exp and now >= exp else n

    async def reserve(self, counters, units):
        now = time.monotonic()
        with self._lock:
            current = [self._count(c.key, now) for c in counters]
            for c, n in zip(counters, current):
                if n + units > c.limit:
                    return c.scope
            for c, n in zip(counters, current):
                self._counts[c.key] = (n + units, now + c.ttl)
        return None

    async def release(self, counters, units):
        now = time.monotonic()
        with self._lock:
            for c in counters:
                n, exp = self._counts.get(c.key, (0, now + c.ttl))
                self._counts[c.key] = (max(0, n - units), exp)

    async def begin(self, key, fingerprint):
        now = time.monotonic()
        with self._lock:
            rec = self._idem.get(key)
            if rec and rec["exp"] <= now:
                rec = None
            if rec is None:
                self._idem[key] = {"fp": fingerprint, "state": "pending", "exp": now + 120}
                return "new", None
            if rec["fp"] != fingerprint:
                return "mismatch", None
            if rec["state"] == "done":
                return "replay", rec["response"]
            return "in_progress", None

    async def complete(self, key, fingerprint, response):
        with self._lock:
            self._idem[key] = {"fp": fingerprint, "state": "done", "response": response,
                               "exp": time.monotonic() + 86400}

    async def abandon(self, key):
        with self._lock:
            self._idem.pop(key, None)

    async def aclose(self) -> None:
        return None


class RedisState:
    """Shared by every worker. Reserve is ONE atomic Lua step, so two simultaneous
    calls cannot both slip under a limit. Run Redis without eviction for these keys.
    If a counter is missing (Redis restarted) it is re-seeded from the pull ledger,
    so a lost counter cannot hand out a fresh budget."""

    _RESERVE = """
    local units = tonumber(ARGV[1])
    local n = #KEYS
    for i = 1, n do
      local cur = tonumber(redis.call('GET', KEYS[i]) or '0')
      if cur + units > tonumber(ARGV[1 + i]) then return i end
    end
    for i = 1, n do
      redis.call('INCRBY', KEYS[i], units)
      if redis.call('TTL', KEYS[i]) < 0 then redis.call('EXPIRE', KEYS[i], tonumber(ARGV[1 + n + i])) end
    end
    return 0
    """
    _RELEASE = """
    for i = 1, #KEYS do
      if redis.call('DECRBY', KEYS[i], tonumber(ARGV[1])) < 0 then redis.call('SET', KEYS[i], 0, 'KEEPTTL') end
    end
    return 0
    """

    def __init__(self, url: Optional[str] = None, seed: Optional[Callable[..., Any]] = None,
                 client: Any = None) -> None:
        self._url, self._seed, self._client = url or os.getenv("REDIS_URL"), seed, client
        self._explicit_url = bool(url)
        self._reserve_script = self._release_script = None

    async def _r(self) -> Any:
        # An explicit client or url is used as given. Otherwise the client for THIS event loop:
        # a redis.asyncio client must not be shared across loops, and the pipeline has several.
        if self._client is None and self._explicit_url:
            import redis.asyncio as aioredis   # imported here so the server runs without it
            self._client = aioredis.from_url(self._url, decode_responses=True,
                                             socket_timeout=2, socket_connect_timeout=2)
        return self._client if self._client is not None else _shared_redis()

    async def reserve(self, counters, units):
        r = await self._r()
        if self._seed is not None:
            for c in counters:
                if not await r.exists(c.key):
                    used = await self._seed(c.kind, c.subject_id, c.since)
                    if used:
                        await r.set(c.key, int(used), nx=True, ex=c.ttl)
        res = await r.register_script(self._RESERVE)(
            keys=[c.key for c in counters],
            args=[units, *[c.limit for c in counters], *[c.ttl for c in counters]])
        return None if int(res) == 0 else counters[int(res) - 1].scope

    async def release(self, counters, units):
        r = await self._r()
        await r.register_script(self._RELEASE)(keys=[c.key for c in counters], args=[units])

    async def begin(self, key, fingerprint):
        r = await self._r()
        pending = json.dumps({"fp": fingerprint, "state": "pending"})
        for _ in range(2):     # the record may expire between SET NX and GET
            if await r.set(key, pending, nx=True, ex=120):
                return "new", None
            raw = await r.get(key)
            if raw is None:
                continue
            rec = json.loads(raw)
            if rec["fp"] != fingerprint:
                return "mismatch", None
            if rec["state"] == "done":
                return "replay", rec["response"]
            return "in_progress", None
        return "in_progress", None

    async def complete(self, key, fingerprint, response):
        r = await self._r()
        await r.set(key, json.dumps({"fp": fingerprint, "state": "done", "response": response},
                                    default=str), ex=86400)

    async def abandon(self, key):
        r = await self._r()
        await r.delete(key)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
            self._reserve_script = self._release_script = None


# -- pull ledger ------------------------------------------------------------------


class PullLedger(Protocol):
    async def record(self, row: dict[str, Any]) -> None: ...

    async def units_used(self, kind: str, subject_id: str, since: datetime) -> int: ...

    async def has_charged_key(self, tenant_id: str, tool: str, key: str) -> bool: ...


class InMemoryPullLedger:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    async def record(self, row):
        key = row.get("idempotency_key")
        if key and any(r["tenant_id"] == row["tenant_id"] and r["tool"] == row["tool"]
                       and r.get("idempotency_key") == key for r in self.rows):
            return                              # same rule as the unique index
        self.rows.append({**row, "created_at": datetime.now(timezone.utc)})

    async def units_used(self, kind, subject_id, since):
        field = {"tenant": "tenant_id", "subscriber": "subscriber_id", "run": "run_id"}[kind]
        return sum(r["units"] for r in self.rows
                   if r.get(field) == subject_id and r["created_at"] >= since)

    async def has_charged_key(self, tenant_id, tool, key):
        return any(r["tenant_id"] == tenant_id and r["tool"] == tool
                   and r.get("idempotency_key") == key for r in self.rows)


class PostgresPullLedger:
    """Writes pull_ledger (pull_ledger.sql). The role needs INSERT and SELECT only."""

    _COLUMNS = ("request_id", "tenant_id", "client_id", "client_type", "subscriber_id", "run_id",
                "tool", "units", "reserved_units", "outcome", "idempotency_key", "consent_id")
    _SUM_BY = {"tenant": "tenant_id", "subscriber": "subscriber_id", "run": "run_id"}

    def __init__(self, dsn: Optional[str] = None, pool: Any = None) -> None:
        self._dsn = dsn or os.getenv("PULL_LEDGER_DATABASE_URL")
        self._pool = pool
        self._lock: Optional[asyncio.Lock] = None

    async def _get_pool(self) -> Any:
        if self._pool is None:
            if self._lock is None:
                self._lock = asyncio.Lock()
            async with self._lock:
                if self._pool is None:
                    self._pool = await _make_pg_pool(self._dsn, "MCP_LEDGER_POOL_MAX")
        return self._pool

    async def record(self, row):
        pool = await self._get_pool()
        cols = ", ".join(self._COLUMNS)
        marks = ", ".join(f"${i + 1}" for i in range(len(self._COLUMNS)))
        await pool.execute(f"insert into pull_ledger ({cols}) values ({marks}) on conflict do nothing",
                           *[row.get(c) for c in self._COLUMNS])

    async def units_used(self, kind, subject_id, since):
        pool = await self._get_pool()
        col = self._SUM_BY[kind]                  # whitelisted, never user input
        return int(await pool.fetchval(
            f"select coalesce(sum(units), 0) from pull_ledger where {col} = $1 and created_at >= $2",
            subject_id, since))

    async def has_charged_key(self, tenant_id, tool, key):
        pool = await self._get_pool()
        return bool(await pool.fetchval(
            "select exists (select 1 from pull_ledger "
            "where tenant_id = $1 and tool = $2 and idempotency_key = $3)", tenant_id, tool, key))

    async def aclose(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


_state: Optional[StateStore] = None
_pull_ledger: Optional[PullLedger] = None
_ledger_warned = False


def set_state(state: Optional[StateStore]) -> None:
    global _state
    _state = state


def set_pull_ledger(ledger: Optional[PullLedger]) -> None:
    global _pull_ledger
    _pull_ledger = ledger


async def _seed_from_ledger(kind: str, subject_id: str, since: datetime) -> int:
    return await _get_pull_ledger().units_used(kind, subject_id, since)


def _get_state() -> StateStore:
    global _state
    if _state is None:
        if os.getenv("MCP_STATE_BACKEND", "memory").strip().lower() == "redis":
            _state = RedisState(seed=_seed_from_ledger)
        else:
            _state = MemoryState()
    return _state


def _require_shared_backends(*, ledger: bool) -> None:
    """In live, quotas, idempotency, confirmations and the spend record must survive a restart and be
    the same on every worker. Raises RuntimeError (callers turn it into a refusal) when they are
    per-process. MCP_ALLOW_MEMORY_STATE / MCP_ALLOW_MEMORY_LEDGER=true accept that for ONE worker."""
    if not _is_live():
        return
    if isinstance(_get_state(), MemoryState) and not _env_bool("MCP_ALLOW_MEMORY_STATE", False):
        raise RuntimeError("live mode needs MCP_STATE_BACKEND=redis: quotas, idempotency and confirmations "
                           "would otherwise be per worker and lost on restart")
    if ledger and isinstance(_get_pull_ledger(), InMemoryPullLedger) and not _env_bool("MCP_ALLOW_MEMORY_LEDGER", False):
        raise RuntimeError("live mode needs PULL_LEDGER_DATABASE_URL: the record of what was spent "
                           "would otherwise be lost on restart")


def _get_pull_ledger() -> PullLedger:
    global _pull_ledger, _ledger_warned
    if _pull_ledger is None:
        if os.getenv("PULL_LEDGER_DATABASE_URL"):
            _pull_ledger = PostgresPullLedger()
        else:
            if not _ledger_warned:
                logger.warning("PULL_LEDGER_DATABASE_URL is not set: paid calls are recorded "
                               "in memory only and are lost on restart")
                _ledger_warned = True
            _pull_ledger = InMemoryPullLedger()
    return _pull_ledger


async def _bounded(coro: Any) -> Any:
    return await asyncio.wait_for(coro, _env_int("MCP_STATE_TIMEOUT_MS", 1000) / 1000)


# -- one paid call -------------------------------------------------------------------


class PaidDenied(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


@dataclass
class _PaidCall:
    units: int
    counters: list[_Counter]
    idem_key: Optional[str] = None
    fingerprint: Optional[str] = None
    replay: Optional[dict[str, Any]] = None


async def begin_paid_call(
    client: ClientContext, tool_name: str, arguments: dict[str, Any], units: int,
    idempotency_key: Optional[str],
) -> _PaidCall:
    pc = _PaidCall(units=units, counters=[])
    internal = client.client_type is ClientType.INTERNAL
    if not internal:        # trusted in-process code (the pipeline) keeps working as before
        try:
            _require_shared_backends(ledger=True)
        except RuntimeError as e:
            logger.error("Paid call refused: %s", e)
            raise PaidDenied("quota_unavailable", "Paid calls are disabled: this server is not set up for live use")
    state = _get_state()

    if idempotency_key and not internal:
        if not _IDEM_KEY.match(idempotency_key):
            raise PaidDenied("invalid_input", "The idempotency key must be 1-128 characters: "
                             "letters, digits and . _ : -")
        pc.idem_key = f"idem:{client.tenant_id}:{tool_name}:{idempotency_key}"
        pc.fingerprint = _fingerprint(arguments)
        try:
            status, stored = await _bounded(state.begin(pc.idem_key, pc.fingerprint))
        except Exception as e:
            logger.error("Idempotency store unavailable: %s", type(e).__name__)
            raise PaidDenied("idempotency_unavailable",
                             "Retry safety could not be guaranteed, so the call was refused", True)
        if status == "replay":
            pc.replay = stored
            return pc
        if status == "in_progress":
            raise PaidDenied("request_in_progress", "An identical request is still running", True)
        if status == "mismatch":
            raise PaidDenied("idempotency_key_reused",
                             "This idempotency key was already used with different arguments")
        try:   # backstop: the stored result may have been lost, but the ledger remembers
            seen = await _bounded(
                _get_pull_ledger().has_charged_key(client.tenant_id, tool_name, idempotency_key))
        except Exception as e:
            logger.error("Pull ledger unavailable: %s", type(e).__name__)
            await _quiet(state.abandon(pc.idem_key))
            raise PaidDenied("idempotency_unavailable",
                             "Retry safety could not be guaranteed, so the call was refused", True)
        if seen:
            await _quiet(state.abandon(pc.idem_key))
            raise PaidDenied("idempotency_conflict",
                             "This request was already processed and its result is no longer available")

    if not internal:
        try:
            counters = _quota_counters(client)
        except ValueError:
            logger.error("MCP_PLAN_QUOTAS_JSON is invalid: paid calls are refused until it is fixed")
            if pc.idem_key:
                await _quiet(state.abandon(pc.idem_key))
            raise PaidDenied("quota_unavailable",
                             "The spending limit could not be checked, so the call was refused", True)
        if counters:
            try:
                breached = await _bounded(state.reserve(counters, units))
            except Exception as e:
                logger.error("Quota store unavailable: %s", type(e).__name__)
                if pc.idem_key:
                    await _quiet(state.abandon(pc.idem_key))
                raise PaidDenied("quota_unavailable",
                                 "The spending limit could not be checked, so the call was refused", True)
            if breached:
                if pc.idem_key:
                    await _quiet(state.abandon(pc.idem_key))
                raise PaidDenied("quota_exceeded",
                                 f"The {breached.replace('_', ' ')} limit for paid lookups has been reached")
            pc.counters = counters
    return pc


async def _quiet(coro: Any) -> None:
    try:
        await _bounded(coro)
    except Exception as e:
        logger.error("State cleanup failed: %s", type(e).__name__)


async def settle_paid_call(
    pc: _PaidCall, client: ClientContext, tool_name: str, request_id: str,
    charged: int, success: bool, consent_id: Optional[str], audit: dict[str, Any],
) -> None:
    """Give back what was not charged, then record what was. Never raises: the money
    is already spent, so a bookkeeping failure must not turn into a failed call."""
    if pc.counters and charged < pc.units:
        await _quiet(_get_state().release(pc.counters, pc.units - charged))
    if charged <= 0:
        return
    row = {
        "request_id": request_id, "tenant_id": client.tenant_id, "client_id": client.client_id,
        "client_type": client.client_type.value, "subscriber_id": client.subscriber_handle,
        "run_id": client.run_id, "tool": tool_name, "units": charged,
        "reserved_units": pc.units, "outcome": "success" if success else "failed",
        "idempotency_key": pc.idem_key.rsplit(":", 1)[-1] if pc.idem_key else None,
        "consent_id": consent_id,
    }
    try:
        await _bounded(_get_pull_ledger().record(row))
    except Exception as e:
        logger.error("PULL LEDGER WRITE FAILED (%s); row for manual replay: %s",
                     type(e).__name__, json.dumps(row, default=str))
        audit["ledger_write_failed"] = True


async def complete_idempotency(pc: Optional[_PaidCall], response: dict[str, Any], keep: bool) -> None:
    if pc is None or pc.idem_key is None:
        return
    state = _get_state()
    if keep:    # a charged call: a retry must get THIS result, not pay again
        stored = {k: response.get(k) for k in
                  ("success", "tool_name", "result", "error", "error_code", "retryable")}
        await _quiet(state.complete(pc.idem_key, pc.fingerprint, stored))
    else:       # nothing was charged: the same key may try again
        await _quiet(state.abandon(pc.idem_key))




# ── CONFIRMATION TOKENS ──────────────────────────────────────────────────────
#
# "Paid bureau pulls: quota, confirmed in chat" and "Agents prepare one action a
# person must confirm" (architecture). The agent can only PROPOSE; money moves only
# when the person approves in the app. So the approval is a signed token that the
# agent cannot forge:
#
#   1. the app shows the proposal and the person taps Confirm;
#   2. the app's BACKEND (client type app_backend, scope confirm:issue) calls
#      POST /mcp/oauth/confirmations with the tool, the exact arguments and the
#      subscriber, and gets a short-lived token back;
#   3. the agent sends that token with the tools/call, as the X-Confirmation-Token
#      header or params._meta["creditchek.com/confirmation"];
#   4. execute_tool checks the signature, audience and expiry, that the token was
#      issued for THIS tool, THESE arguments, THIS subscriber, tenant, run and
#      client, and that it has not been used. Success spends it; a call that
#      charged nothing gives it back so the person need not confirm twice.
#
# The token carries a keyed hash of the arguments, never the arguments. Who needs
# confirmation is MCP_CONFIRM_CLIENT_TYPES (default creditcliq_agent): lenders are
# metered to their wallet and need none. Only paid tools qualify (_paid_units > 0).
#
# Extra environment
# -----------------
# MCP_CONFIRM_CLIENT_TYPES  comma-separated client types that need a confirmation
#                           for paid tools                       (default creditcliq_agent)

CONFIRM_TOKEN_TYPE = "confirm+jwt"
CONFIRM_DEFAULT_TTL = 300
CONFIRM_MAX_TTL = 900
CONFIRM_META_KEY = "creditchek.com/confirmation"


class ConfirmationDenied(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _confirm_client_types() -> set[str]:
    raw = os.getenv("MCP_CONFIRM_CLIENT_TYPES", "creditcliq_agent")
    return {x.strip() for x in raw.split(",") if x.strip()}


def needs_confirmation_tool(tool_name: str, arguments: dict[str, Any]) -> bool:
    """A tool that a person must approve: any paid tool, and the T3 tools even when free."""
    return tool_name in CONFIRMED_TOOLS or _paid_units(tool_name, arguments) > 0


def confirmation_required(client: ClientContext, tool_name: str, arguments: dict[str, Any]) -> bool:
    if tool_name in CONFIRMED_TOOLS:       # T3: always, for every caller and whatever the config says
        return True
    if client.client_type is ClientType.INTERNAL or client.client_type.value not in _confirm_client_types():
        return False
    if tool_name in UNATTENDED_PAID_TOOLS:     # the scheduled pull: no person is there to confirm
        return False
    return _paid_units(tool_name, arguments) > 0


def _args_mac(tool_name: str, subscriber_handle: str, arguments: dict[str, Any]) -> str:
    body = json.dumps({"tool": tool_name, "sub": subscriber_handle, "args": arguments},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return _keyring.mac(body.encode())


def _confirmations_ready() -> bool:
    return bool(_oauth_issuer() and _resource_uri() and _keyring.ready)


def mint_confirmation(
    confirmed_by: ClientContext, tool_name: str, arguments: dict[str, Any], subscriber_handle: str, *,
    run_id: Optional[str] = None, agent_client_id: Optional[str] = None, ttl: Optional[int] = None,
) -> tuple[str, int, str]:
    """Returns (jwt, expires_in_seconds, jti)."""
    now = int(time.time())
    ttl = max(30, min(ttl or CONFIRM_DEFAULT_TTL, CONFIRM_MAX_TTL))
    jti = uuid.uuid4().hex
    claims: dict[str, Any] = {
        "iss": _oauth_issuer(), "aud": _resource_uri(), "iat": now, "nbf": now, "exp": now + ttl,
        "jti": jti, "sub": subscriber_handle, "tenant_id": confirmed_by.tenant_id, "tool": tool_name,
        "args_mac": _args_mac(tool_name, subscriber_handle, arguments),
        "confirmed_by": confirmed_by.client_id,
    }
    if run_id:
        claims["run_id"] = run_id
    if agent_client_id:
        claims["client_id"] = agent_client_id
    return _keyring.sign(claims, typ=CONFIRM_TOKEN_TYPE), ttl, jti


def verify_confirmation(
    client: ClientContext, tool_name: str, arguments: dict[str, Any], token: Optional[str]
) -> dict[str, Any]:
    """The claims of a valid confirmation for exactly this call, else ConfirmationDenied."""

    if not token:
        raise ConfirmationDenied("confirmation_required", "This call needs the person's confirmation")
    if not _confirmations_ready():
        raise ConfirmationDenied("confirmation_unavailable", "Confirmations are not configured")
    header = _peek_header(token)
    kid = header.get("kid")
    key = _keyring.public_key(kid) if isinstance(kid, str) else None
    if (header.get("alg") != OAUTH_SIGNING_ALG or str(header.get("typ", "")).lower() != CONFIRM_TOKEN_TYPE
            or key is None):
        raise ConfirmationDenied("confirmation_invalid", "The confirmation is not valid")
    try:
        claims = jwt.decode(
            token, key, algorithms=[OAUTH_SIGNING_ALG], audience=_resource_uri(), issuer=_oauth_issuer(),
            leeway=5, options={"require": ["exp", "iat", "nbf", "iss", "aud", "sub", "jti"]})
    except jwt.ExpiredSignatureError:
        raise ConfirmationDenied("confirmation_expired", "The confirmation has expired; ask the person again")
    except jwt.PyJWTError:
        raise ConfirmationDenied("confirmation_invalid", "The confirmation is not valid")

    mismatch = ConfirmationDenied("confirmation_mismatch", "The confirmation was given for a different action")
    mac = claims.get("args_mac")
    if not (isinstance(mac, str) and client.subscriber_handle and claims.get("sub") == client.subscriber_handle
            and claims.get("tenant_id") == client.tenant_id and claims.get("tool") == tool_name
            and hmac.compare_digest(mac, _args_mac(tool_name, client.subscriber_handle, arguments))):
        raise mismatch
    if claims.get("run_id") is not None and claims["run_id"] != client.run_id:
        raise mismatch
    if claims.get("client_id") is not None and claims["client_id"] != client.client_id:
        raise mismatch
    return claims


async def _consume_confirmation(jti: str, mac: str) -> bool:
    """True the first time a confirmation is spent. Raises if the store is down."""
    _require_shared_backends(ledger=False)
    status, _ = await _bounded(_get_state().begin(f"confirm:{jti}", mac))
    return status == "new"


async def _settle_confirmation(jti: str, mac: str, kept: bool) -> None:
    """kept: the action happened, so the confirmation stays spent. Otherwise it is given back."""
    state, key = _get_state(), f"confirm:{jti}"
    await _quiet(state.complete(key, mac, {"consumed": True}) if kept else state.abandon(key))


class ConfirmationRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    subscriber_handle: str
    run_id: Optional[str] = None
    client_id: Optional[str] = None       # the agent the confirmation is for, if known
    ttl_seconds: Optional[int] = None


@router.post("/oauth/confirmations")
async def issue_confirmation(req: ConfirmationRequest, client: ClientContext = Depends(require_client)):
    """Called by an app BACKEND after the person confirms an action in the app."""
    if client.client_type is not ClientType.APP_BACKEND or "confirm:issue" not in client.scopes:
        raise HTTPException(403, "Only an app backend may record a confirmation", headers=_bearer_challenge(
            "insufficient_scope", "confirm:issue is required", "confirm:issue"))
    if not _confirmations_ready():
        raise HTTPException(503, "Confirmations are not configured")
    await enforce_rate_limit(client)
    if req.tool_name not in TOOL_INDEX:
        raise HTTPException(400, f"Unknown tool: {req.tool_name[:60]}")
    for value in (req.subscriber_handle, req.run_id, req.client_id):
        if value is not None and not _OAUTH_ID_RE.match(value):
            raise HTTPException(400, "subscriber_handle, run_id and client_id must be 1-128 characters: "
                                     "letters, digits and . _ : -")
    problems = _validate_args(req.tool_name, req.arguments)
    if problems:
        raise HTTPException(400, "Invalid arguments: " + "; ".join(problems))
    if not needs_confirmation_tool(req.tool_name, req.arguments):
        raise HTTPException(400, "This tool does not need a confirmation")
    token, ttl, jti = mint_confirmation(
        client, req.tool_name, req.arguments, req.subscriber_handle,
        run_id=req.run_id, agent_client_id=req.client_id, ttl=req.ttl_seconds)
    _token_audit("confirmation.issued", confirmed_by=client.client_id, tenant_id=client.tenant_id,
                 tool=req.tool_name, subscriber_handle=req.subscriber_handle, run_id=req.run_id,
                 agent_client_id=req.client_id, jti=jti, expires_in=ttl)
    return JSONResponse({"confirmation_token": token, "expires_in": ttl}, headers=_NO_STORE)




# ── STOP SWITCH ADMIN, DEPLOYMENT CHECKS, READINESS ──────────────────────────


class StopRequest(BaseModel):
    key: str                      # global | tenant:<id> | client:<id> | type:<client_type> | tool:<name>
    reason: str = ""


def _require_stop_admin(client: ClientContext) -> None:
    from .auth import ClientType as _CT
    if client.client_type is not _CT.STAFF and "mcp:admin" not in client.scopes:
        raise HTTPException(403, "Admin token required", headers=_bearer_challenge(
            "insufficient_scope", "admin access required", "mcp:admin"))


def _stop_key(raw: str) -> str:
    key = raw.strip().lower()
    if not _STOP_KEY_RE.match(key):
        raise HTTPException(400, "key must be global, tenant:<id>, client:<id>, type:<client_type> or tool:<name>")
    return key


@router.get("/admin/stops")
async def list_stops(client: ClientContext = Depends(require_client)):
    _require_stop_admin(client)
    await refresh_stops(force=True)
    return {"stops": active_stops(), "shared_store": shared_state_enabled(),
            "shared_store_reachable": not _stop_store_unreachable()}


@router.post("/admin/stops")
async def set_shared_stop(req: StopRequest, client: ClientContext = Depends(require_client)):
    """Switch something off for every worker, at once, without a release."""
    _require_stop_admin(client)
    await enforce_rate_limit(client)
    key = _stop_key(req.key)
    reason = (re.sub(r"[\r\n\x00]", " ", req.reason).strip()[:200]) or "set by an operator"
    if not shared_state_enabled():
        raise HTTPException(409, "Shared stop switches need MCP_STATE_BACKEND=redis; on one host use MCP_STOP_FILE")
    try:
        await asyncio.wait_for(_shared_redis().hset(_STOP_HASH, key, reason),
                               _env_int("MCP_STOP_TIMEOUT_MS", 500) / 1000)
    except Exception as e:
        logger.error("Stop switch NOT set (store unavailable): %s", type(e).__name__)
        raise HTTPException(503, "The stop-switch store could not be reached; nothing was changed")
    _shared_stops["data"][key] = reason
    _shared_stops["ok_at"] = time.monotonic()
    _token_audit("stop.set", by=client.client_id, tenant_id=client.tenant_id, key=key, reason=reason)
    return {"stopped": key}


@router.post("/admin/stops/clear")
async def clear_shared_stop(req: StopRequest, client: ClientContext = Depends(require_client)):
    _require_stop_admin(client)
    await enforce_rate_limit(client)
    key = _stop_key(req.key)
    if not shared_state_enabled():
        raise HTTPException(409, "Shared stop switches need MCP_STATE_BACKEND=redis")
    try:
        removed = await asyncio.wait_for(_shared_redis().hdel(_STOP_HASH, key),
                                         _env_int("MCP_STOP_TIMEOUT_MS", 500) / 1000)
    except Exception as e:
        logger.error("Stop switch NOT cleared (store unavailable): %s", type(e).__name__)
        raise HTTPException(503, "The stop-switch store could not be reached; nothing was changed")
    _shared_stops["data"].pop(key, None)
    _token_audit("stop.cleared", by=client.client_id, tenant_id=client.tenant_id, key=key)
    still = key in ({k.strip().lower() for k in os.getenv("MCP_STOP", "").split(",") if k.strip()}
                    | set(_stops_from_file()) | set(_stops))
    return {"cleared": key, "was_set": bool(removed), "still_stopped_by_env_or_file": still}


def deployment_problems() -> list[tuple[str, str]]:
    """[("error" | "warning", message)] for a LIVE deployment; empty in dev. Reads configuration
    only and connects to nothing. Errors mean the server must not take live traffic."""
    if not _is_live():
        return []
    out: list[tuple[str, str]] = []

    def err(m: str) -> None:
        out.append(("error", m))

    if not (_oauth_issuer() and _resource_uri()):
        err("MCP_OAUTH_ISSUER and MCP_RESOURCE_URI are required")
    if _env_bool("MCP_OAUTH_DEV_KEYS", False):
        err("MCP_OAUTH_DEV_KEYS is on: tokens die on restart and differ between workers")
    elif not os.getenv("MCP_SIGNING_KEY_PEM", "").strip():
        err("MCP_SIGNING_KEY_PEM is required (the same key on every worker)")
    redis_state = shared_state_enabled()
    if redis_state and not os.getenv("REDIS_URL", "").strip():
        err("REDIS_URL is required when MCP_STATE_BACKEND=redis")
    if not (redis_state or (_state is not None and not isinstance(_state, MemoryState))) \
            and not _env_bool("MCP_ALLOW_MEMORY_STATE", False):
        err("MCP_STATE_BACKEND=redis is required: quotas, idempotency, confirmations, rate limits and stop switches are per worker otherwise")
    if not (os.getenv("PULL_LEDGER_DATABASE_URL") or (_pull_ledger is not None and not isinstance(_pull_ledger, InMemoryPullLedger))) \
            and not _env_bool("MCP_ALLOW_MEMORY_LEDGER", False):
        err("PULL_LEDGER_DATABASE_URL is required: the spend record would be lost on restart")
    if _get_consent_ledger() is None:
        err("no consent ledger: set CONSENT_DATABASE_URL (or set_consent_ledger); every subscriber call would be refused")
    if not (_audit_sink or os.getenv("AUDIT_DATABASE_URL")):
        out.append(("error" if not os.getenv("MCP_AUDIT_FILE") else "warning",
                    "no audit database: set AUDIT_DATABASE_URL (a file is not queryable or append-only)"))
    if os.getenv("MCP_REDACTION_MODE", "enforce").strip().lower() == "report":
        err("MCP_REDACTION_MODE=report returns unredacted results")
    if not _env_bool("MCP_VALIDATE_ARGS", True):
        err("MCP_VALIDATE_ARGS=false turns off argument checks")
    if not _env_bool("MCP_REQUIRE_AGENT_TOOL_LISTS", True):
        err("MCP_REQUIRE_AGENT_TOOL_LISTS=false lets a CreditCliq agent hold every tool its scopes allow")
    for flag in ("MCP_ALLOW_SELF_ASSERTED_SUBJECT", "MCP_ALLOW_WILDCARD_SCOPES",
                 "MCP_STOP_FILE_FAIL_OPEN", "MCP_STOP_STORE_FAIL_OPEN"):
        if _env_bool(flag, False):
            err(f"{flag}=true is a development or rollback switch")
    for flag in ("MCP_ALLOW_LEGACY_TOKENS", "MCP_LEGACY_PROTOCOL"):
        if _env_bool(flag, False):
            out.append(("warning", f"{flag} is on: remove it once the cutover counters are zero"))
    if _env_int("MCP_TRUSTED_PROXY_HOPS", 0) == 0:
        out.append(("warning", "MCP_TRUSTED_PROXY_HOPS is 0: behind a load balancer every caller shares one address"))
    return out


def assert_deployment_ready() -> None:
    """Call once at application start-up. Raises RuntimeError listing every error."""
    problems = deployment_problems()
    for level, message in problems:
        (logger.error if level == "error" else logger.warning)("Deployment check: %s", message)
    errors = [m for level, m in problems if level == "error"]
    if errors:
        raise RuntimeError("MCP server is not ready for live use: " + "; ".join(errors))


@router.get("/ready")
async def readiness():
    """For a load balancer: 200 or 503, with no detail (the reasons are in the log)."""
    errors = [m for level, m in deployment_problems() if level == "error"]
    redis_ok = True
    if shared_state_enabled():
        try:
            await asyncio.wait_for(_shared_redis().ping(), 1.0)
        except Exception:
            redis_ok = False
    ok = not errors and redis_ok
    if not ok:
        logger.error("Not ready: %s", "; ".join(errors) or "Redis unreachable")
    return JSONResponse({"ready": ok}, status_code=200 if ok else 503)