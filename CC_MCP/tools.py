"""Tool catalogue, upstream CreditChek HTTP client (cache, retries, circuit breakers) and the KYC / credit / Recovapro / income handlers.

Part of the CreditChek MCP server package (split from the original single-file mcp.py).
See __init__.py for the environment variables.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
import weakref
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional, Protocol
import httpx

logger = logging.getLogger(__name__)

from .auth import (
    ClientContext,
    ClientType,
    _TRACE,
    _base_url,
    _cache_ttl,
    _env_bool,
    _env_int,
    _err,
    _http_failure,
    _verify_tls,
    mask,
    metrics,
)

# ── TOOL DEFINITIONS ─────────────────────────────────────────────────────────

BVN_PATTERN = r"^[0-9]{11}$"
DOB_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def _s(description: Optional[str] = None, **extra: Any) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "string"}
    if description:
        d["description"] = description
    d.update(extra)
    return d


# MCP tool annotations: hints clients (and agent frameworks) use to decide what is
# safe to auto-approve or call in parallel. Lookups are read-only, repeatable and
# reach an external system.
_LOOKUP_HINTS = {"readOnlyHint": True, "idempotentHint": True, "openWorldHint": True}


def _tool(
    name: str,
    description: str,
    properties: dict,
    required: list[str],
    annotations: Optional[dict[str, Any]] = None,
) -> dict:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": required},
        "annotations": annotations or dict(_LOOKUP_HINTS),
    }


TOOLS: list[dict[str, Any]] = [
    # KYC
    _tool(
        "kyc_verify_bvn",
        "Verify BVN. If first_name/last_name/dob are supplied the result carries an "
        "identity_match block saying whether they agree with the BVN record.",
        {
            "bvn": _s("11-digit BVN", pattern=BVN_PATTERN),
            "first_name": _s("First name to match against the record"),
            "last_name": _s("Last name to match against the record"),
            "dob": _s("Date of birth (YYYY-MM-DD) to match", pattern=DOB_PATTERN),
        },
        ["bvn"],
    ),
    _tool(
        "kyc_verify_nin",
        "Verify NIN. Supplying first_name/last_name/dob adds an identity_match block.",
        {
            "nin": _s("11-digit NIN", pattern=BVN_PATTERN),
            "first_name": _s(),
            "last_name": _s(),
            "dob": _s("Date of birth (YYYY-MM-DD)", pattern=DOB_PATTERN),
        },
        ["nin"],
    ),
    _tool(
        "kyc_verify_account_number",
        "Verify bank account number and get account holder details",
        {
            "account_number": _s("10-digit account number"),  # no pattern: original did not enforce one
            "bank_code": _s("Bank code (e.g. 058 for GTBank)"),
        },
        ["account_number", "bank_code"],
    ),
    _tool(
        "kyc_verify_drivers_license",
        "Verify driver's license - REQUIRES first_name, last_name and dob",
        {
            "drivers_license": _s("Driver's license number"),
            "first_name": _s("First name (REQUIRED)"),
            "last_name": _s("Last name (REQUIRED)"),
            "dob": _s("Date of birth YYYY-MM-DD (REQUIRED)", pattern=DOB_PATTERN),
        },
        ["drivers_license", "first_name", "last_name", "dob"],
    ),
    _tool(
        "kyc_verify_international_passport",
        "Verify international passport - REQUIRES first_name, last_name and dob",
        {
            "passport_number": _s("Passport number"),
            "first_name": _s("First name (REQUIRED)"),
            "last_name": _s("Last name (REQUIRED)"),
            "dob": _s("Date of birth YYYY-MM-DD (REQUIRED)", pattern=DOB_PATTERN),
        },
        ["passport_number", "first_name", "last_name", "dob"],
    ),
    _tool(
        "kyc_verify_cac_rc",
        "Verify Corporate Affairs Commission (CAC) registration certificate",
        {
            "rc_number": _s("RC number (e.g. RC123456)"),
            "company_name": _s("Company name for matching"),
        },
        ["rc_number"],
    ),
    _tool(
        "kyc_intelligent_verify",
        "Verify a customer using the best identifier available "
        "(BVN > NIN > account > driver's license > passport > RC number)",
        {
            "customer_data": {
                "type": "object",
                "description": "Raw customer data with any available identifiers",
                "properties": {
                    k: _s()
                    for k in (
                        "bvn nin account_number bank_code drivers_license passport_number "
                        "rc_number company_name first_name last_name dob phone email"
                    ).split()
                },
            }
        },
        ["customer_data"],
    ),
    # Credit bureaus
    _tool(
        "credit_crc_individual",
        "Query CRC credit bureau for an individual report",
        {"bvn": _s(pattern=BVN_PATTERN)},
        ["bvn"],
    ),
    _tool(
        "credit_registry_individual",
        "Query Credit Registry for an individual",
        {"bvn": _s(pattern=BVN_PATTERN)},
        ["bvn"],
    ),
    _tool(
        "credit_firstcentral_individual",
        "Query FirstCentral credit bureau for an individual",
        {"bvn": _s(pattern=BVN_PATTERN)},
        ["bvn"],
    ),
    _tool(
        "credit_crc_sme",
        "Query CRC SME bureau for a business credit report",
        {"rc_number": _s("Company RC number")},
        ["rc_number"],
    ),
    _tool(
        "credit_firstcentral_sme",
        "Query FirstCentral SME bureau for a business",
        {"rc_number": _s("Company RC number")},
        ["rc_number"],
    ),
    _tool(
        "credit_sme_premium",
        "Query the CreditChek SME premium report for a business (higher cost)",
        {"rc_number": _s("Company RC number")},
        ["rc_number"],
    ),
    _tool(
        "credit_intelligent_bureau_check",
        "Query ALL relevant bureaus in parallel: the three individual bureaus when "
        "a bvn is given, CRC + FirstCentral SME when an rc_number is given",
        {
            "subject_data": {
                "type": "object",
                "description": "Raw subject data (individual and/or business)",
                "properties": {k: _s() for k in "bvn rc_number".split()},
            }
        },
        ["subject_data"],
    ),
    # Recovapro
    _tool(
        "recovapro_verify_mandate",
        "Verify e-mandate status via Recovapro (full result incl. borrower details)",
        {"mandate_id": _s("Mandate ID from Recovapro")},
        ["mandate_id"],
    ),
    _tool(
        "recovapro_get_mandate_details",
        "Get full mandate details (same payload as verify; kept for compatibility)",
        {"mandate_id": _s("Mandate ID")},
        ["mandate_id"],
    ),
    _tool(
        "recovapro_check_mandate_status",
        "Quick mandate status check: status, is_active, next debit date. No borrower PII.",
        {"mandate_id": _s("Mandate ID")},
        ["mandate_id"],
    ),
    # Income Insight: existing insights for the ONE subscriber the token is bound to
    _tool(
        "income_get_insight",
        "Existing income insights for the subscriber this token is bound to: average "
        "monthly income, total received, total spent, estimated recurring expenses, "
        "monthly balances. Reads insights already computed from the subscriber's "
        "statements; nothing is uploaded or recomputed. Needs the subscriber's consent. "
        "Takes no arguments: the subscriber comes from the token.",
        {},
        [],
    ),
    # recovapro_list_customer_mandates was removed: its schema required a field it
    # never accepted and no handler or CreditChek endpoint exists for it. Re-add it
    # once the real list endpoint is known.
]

TOOL_INDEX: dict[str, dict[str, Any]] = {t["name"]: t for t in TOOLS}


def _validate_args(tool_name: str, args: dict[str, Any]) -> list[str]:
    """Cheap pre-flight check so malformed input never costs a paid lookup.
    Messages never echo the offending value (it may be a BVN)."""
    schema = TOOL_INDEX[tool_name]["inputSchema"]
    problems = []
    for key in schema.get("required", []):
        if args.get(key) in (None, "", {}):
            problems.append(f"{key} is required")
    for key, spec in schema.get("properties", {}).items():
        value = args.get(key)
        if value is not None and spec.get("type") == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                problems.append(f"{key} must be an integer")
            elif not spec.get("minimum", value) <= value <= spec.get("maximum", value):
                problems.append(f"{key} is out of range")
            continue
        pattern = spec.get("pattern")
        if value is None or not pattern:
            continue
        if not (isinstance(value, str) and re.search(pattern, value)):
            problems.append(f"{key} has an invalid format")
    return problems


# ── UPSTREAM TRANSPORT: shared client, retries, cache, single-flight ─────────


@dataclass
class UpstreamResponse:
    status_code: int
    body: Any  # parsed JSON, or None if the body was not JSON
    text: str  # first 500 chars of the raw body, for error messages


class _LoopState:
    """One httpx client / semaphore / in-flight map per event loop. The pipeline
    can call execute_tool from more than one loop (e.g. a worker thread), and an
    AsyncClient must not be shared across loops."""

    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=5.0),
            verify=_verify_tls(),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
        )
        self.sem = asyncio.Semaphore(_env_int("MCP_MAX_CONCURRENCY", 8))
        self.inflight: dict[str, asyncio.Future] = {}


try:
    _states: Any = weakref.WeakKeyDictionary()
except Exception:  # pragma: no cover
    _states = {}


def _loop_state() -> _LoopState:
    loop = asyncio.get_running_loop()
    try:
        st = _states.get(loop)
        if st is None:
            st = _states[loop] = _LoopState()
    except TypeError:  # loop type not weak-referenceable
        key = id(loop)
        st = _states.setdefault(key, _LoopState()) if isinstance(_states, dict) else _LoopState()
    return st


async def aclose_http_client() -> None:
    """Call from the FastAPI lifespan shutdown hook."""
    try:
        st = _states.pop(asyncio.get_running_loop(), None)
    except Exception:
        st = None
    if st:
        await st.client.aclose()


class _TTLCache:
    def __init__(self) -> None:
        self._d: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any:
        with self._lock:
            item = self._d.get(key)
            if item is None:
                return None
            expires, value = item
            if expires < time.monotonic():
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return copy.deepcopy(value)

    def set(self, key: str, value: Any, ttl: int) -> None:
        if ttl <= 0:
            return
        with self._lock:
            self._d[key] = (time.monotonic() + ttl, copy.deepcopy(value))
            self._d.move_to_end(key)
            while len(self._d) > _env_int("MCP_CACHE_MAX_ENTRIES", 1000):
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


_cache = _TTLCache()

_RETRY_STATUS = {429}
_MAX_RETRIES = 2

# execute_tool(upstream_retries=N) overrides _MAX_RETRIES for the calls it makes.
# The in-process pipeline passes 0 and owns its own backoff, so a rate-limited
# lookup is retried by one layer, not two stacked ones.
_RETRIES: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "mcp_upstream_retries", default=None
)


# Whose lookup this is. The cache and single-flight are keyed on it so one business
# is never served another's result (each lender needs its own lookup, consent and
# audit trail). execute_tool sets it from its business_id; calls with none run in
# "_internal". MCP_CACHE_SCOPE=global turns the scoping off.
_CACHE_SCOPE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "mcp_cache_scope", default="_internal"
)


def _cache_scope() -> str:
    if os.getenv("MCP_CACHE_SCOPE", "business").strip().lower() == "global":
        return "_global"
    return _CACHE_SCOPE.get()


def _max_retries() -> int:
    override = _RETRIES.get()
    return _MAX_RETRIES if override is None else max(0, override)


def _cache_key(method: str, url: str, params: Any, json_body: Any) -> str:
    # Hashed so identifiers (BVN etc.) are not sitting in plain text as keys.
    raw = json.dumps(
        [_cache_scope(), method, url, params, json_body], sort_keys=True, default=str
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _cacheable(resp: UpstreamResponse) -> bool:
    if resp.status_code != 200 or resp.body is None:
        return False
    if isinstance(resp.body, dict):
        if resp.body.get("error") is True or resp.body.get("status") is False:
            return False
    return True


# ── CIRCUIT BREAKERS (upstream calls) ────────────────────────────────────────
#
# When CreditChek, or one bureau behind it, is down or timing out, every call would wait
# out its timeout and retries, tying up the concurrency limit and making the outage
# worse. A breaker per dependency notices and fails fast instead:
#
#   closed     normal. Failures are counted.
#   open       calls fail at once with code upstream_unavailable (retryable) and are NEVER
#              sent, so they are not billed and use no quota (a paid call's units are
#              refunded and its confirmation given back, as for any call that charged nothing).
#   half-open  after the open period ONE probe call goes through. Success closes the breaker;
#              failure reopens it for twice as long, up to a cap.
#
# What counts as the dependency failing: connection errors and timeouts, HTTP 5xx, and HTTP
# 429 after the retries are used up. What does not: 400, 401, 403, 404 (the request or the
# data, not the service). The breaker opens after MCP_BREAKER_CONSECUTIVE failures in a row,
# or when at least MCP_BREAKER_FAILURE_RATE of the last MCP_BREAKER_MIN_CALLS-or-more calls in
# the window failed. A cancelled call or a bug in this server counts as neither.
#
# Dependencies are told apart by URL path (identity/verifyData, credit/crc, credit/first-central,
# credit/sme/crc, income/insight-data, recova/consent/business), so one bureau being down does
# not stop the others, and a bureau fan-out simply reports that bureau as failed. State is per
# process: each worker learns separately, which costs a few extra failures and needs no shared
# store. Transitions are written to the audit log (breaker.open, breaker.half_open,
# breaker.closed) and the state is in /mcp/metrics ("breakers").
#
# Environment
# -----------
# MCP_BREAKER_ENABLED           (default true)
# MCP_BREAKER_CONSECUTIVE       failures in a row that open it               (default 5)
# MCP_BREAKER_FAILURE_RATE      failed share of the window that opens it     (default 0.5)
# MCP_BREAKER_MIN_CALLS         calls needed in the window before the rate applies (default 10)
# MCP_BREAKER_WINDOW_SECONDS    length of that window                        (default 30)
# MCP_BREAKER_OPEN_SECONDS      first open period                            (default 30)
# MCP_BREAKER_MAX_OPEN_SECONDS  longest open period after repeated failures  (default 300)

_clock: Callable[[], float] = time.monotonic       # tests replace this to move time
_BREAKER_MAX_KEYS = 100


class CircuitOpen(Exception):
    def __init__(self, dependency: str, retry_after: float):
        super().__init__(f"circuit open for {dependency}")
        self.dependency, self.retry_after = dependency, max(0.0, retry_after)


def _breaker_key(url: str) -> str:
    """The dependency a URL belongs to: its path under the API base, without ids."""
    from urllib.parse import urlparse
    base_path = urlparse(_base_url()).path.rstrip("/")
    path = urlparse(url).path
    if base_path and path.startswith(base_path):
        path = path[len(base_path):]
    parts = [p for p in path.split("/") if p]
    if not parts:
        return "upstream"
    head = parts[0]
    depth = 3 if (head == "recova" or parts[:2] == ["credit", "sme"]) else 2
    key = []
    for p in parts[:depth]:
        if p.isdigit() or (len(p) >= 8 and any(c.isdigit() for c in p)):    # an id, not a route
            break
        key.append(p)
    return "/".join(key) or head


@dataclass(frozen=True)
class _BreakerConfig:
    consecutive: int
    rate: float
    min_calls: int
    window: float
    open_s: float
    max_open_s: float


def _breaker_config() -> _BreakerConfig:
    return _BreakerConfig(
        consecutive=max(1, _env_int("MCP_BREAKER_CONSECUTIVE", 5)),
        rate=float(os.getenv("MCP_BREAKER_FAILURE_RATE", "0.5")),
        min_calls=max(1, _env_int("MCP_BREAKER_MIN_CALLS", 10)),
        window=float(os.getenv("MCP_BREAKER_WINDOW_SECONDS", "30")),
        open_s=float(os.getenv("MCP_BREAKER_OPEN_SECONDS", "30")),
        max_open_s=float(os.getenv("MCP_BREAKER_MAX_OPEN_SECONDS", "300")),
    )


class _Breaker:
    def __init__(self, key: str) -> None:
        self.key = key
        self._lock = threading.Lock()
        self.state = "closed"
        self.consecutive = 0
        self.window: deque[tuple[float, bool]] = deque()
        self.opened_at = 0.0
        self.open_for = 0.0
        self.probing = False
        self.trips = 0
        self.short_circuited = 0

    def _announce(self, name: str) -> None:
        from .policy import _emit_audit  # back-edge: imported late to avoid a cycle
        logger.warning("Circuit %s for %s", name, self.key) if name != "closed" else \
            logger.info("Circuit closed for %s", self.key)
        _emit_audit({"event": f"breaker.{name}", "dependency": self.key,
                     "open_for_seconds": round(self.open_for, 1) if name == "open" else None})

    def before(self) -> bool:
        """Permission to send. True means this call is the half-open probe. Raises CircuitOpen."""
        cfg, now, announce = _breaker_config(), _clock(), None
        try:
            with self._lock:
                if self.state == "open":
                    wait = self.opened_at + self.open_for - now
                    if wait > 0:
                        self.short_circuited += 1
                        raise CircuitOpen(self.key, wait)
                    self.state, self.probing, announce = "half_open", False, "half_open"
                if self.state == "half_open":
                    if self.probing:
                        self.short_circuited += 1
                        raise CircuitOpen(self.key, 1.0)
                    self.probing = True
                    return True
                return False
        finally:
            if announce:
                self._announce(announce)

    def abandon(self, probe: bool) -> None:
        """The call ended without telling us anything about the dependency."""
        if probe:
            with self._lock:
                self.probing = False

    def record(self, ok: bool, probe: bool) -> None:
        cfg, now, announce = _breaker_config(), _clock(), None
        with self._lock:
            if probe:
                self.probing = False
                if ok:
                    self.state, self.consecutive, self.open_for = "closed", 0, 0.0
                    self.window.clear()
                    announce = "closed"
                else:
                    self._open(now, cfg, doubled=True)
                    announce = "open"
            elif self.state == "closed":
                self.window.append((now, ok))
                while self.window and now - self.window[0][0] > cfg.window:
                    self.window.popleft()
                self.consecutive = 0 if ok else self.consecutive + 1
                failed = sum(1 for _, good in self.window if not good)
                if not ok and (self.consecutive >= cfg.consecutive or (
                        len(self.window) >= cfg.min_calls and failed / len(self.window) >= cfg.rate)):
                    self._open(now, cfg, doubled=False)
                    announce = "open"
            # a result for a call that started before the breaker opened is ignored
        if announce:
            self._announce(announce)

    def _open(self, now: float, cfg: _BreakerConfig, doubled: bool) -> None:
        self.open_for = min(max(self.open_for, cfg.open_s) * (2 if doubled else 1), cfg.max_open_s)
        self.state, self.opened_at, self.trips = "open", now, self.trips + 1
        self.consecutive = 0
        self.window.clear()

    def snapshot(self) -> dict[str, Any]:
        now = _clock()
        with self._lock:
            failed = sum(1 for _, good in self.window if not good)
            wait = self.opened_at + self.open_for - now if self.state == "open" else 0.0
            state = "half_open" if self.state == "open" and wait <= 0 else self.state
            return {"state": state, "trips": self.trips, "short_circuited": self.short_circuited,
                    "consecutive_failures": self.consecutive, "window_calls": len(self.window),
                    "failure_rate": round(failed / len(self.window), 2) if self.window else 0.0,
                    "retry_after_seconds": round(max(0.0, wait), 1)}


_breakers: dict[str, _Breaker] = {}
_breakers_lock = threading.Lock()


def _breaker_for(url: str) -> Optional[_Breaker]:
    if not _env_bool("MCP_BREAKER_ENABLED", True):
        return None
    key = _breaker_key(url)
    with _breakers_lock:
        found = _breakers.get(key)
        if found is None:
            if len(_breakers) >= _BREAKER_MAX_KEYS:
                key = "other"
                found = _breakers.get(key)
            if found is None:
                found = _breakers[key] = _Breaker(key)
        return found


def reset_breakers() -> None:
    with _breakers_lock:
        _breakers.clear()


def breaker_snapshot() -> dict[str, Any]:
    with _breakers_lock:
        items = list(_breakers.items())
    return {key: b.snapshot() for key, b in sorted(items)}


async def _send_unprotected(
    method: str, url: str, params: Any, json_body: Any
) -> UpstreamResponse:
    """One logical request: concurrency-limited, retried on connect errors and
    HTTP 429 only. Read timeouts are NOT retried: the call may already have been
    processed (and billed)."""
    token = os.getenv("CREDITCHEK_TOKEN", "").strip()
    if not token:
        raise RuntimeError("CREDITCHEK_TOKEN not configured")
    headers = {
        "token": token,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    trace = _TRACE.get()
    if trace is not None:
        headers["traceparent"] = trace.traceparent()
        if trace.tracestate:
            headers["tracestate"] = trace.tracestate
    st = _loop_state()
    attempt = 0
    max_retries = _max_retries()
    while True:
        try:
            async with st.sem:
                resp = await st.client.request(
                    method, url, params=params, json=json_body, headers=headers
                )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if attempt >= max_retries:
                raise
        else:
            if resp.status_code not in _RETRY_STATUS or attempt >= max_retries:
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                return UpstreamResponse(resp.status_code, body, resp.text[:500])
        attempt += 1
        metrics.bump("retries")
        await asyncio.sleep(0.4 * (2 ** (attempt - 1)))


async def _send(
    method: str, url: str, params: Any, json_body: Any
) -> UpstreamResponse:
    """_send_unprotected behind the circuit breaker for this URL's dependency."""
    breaker = _breaker_for(url)
    probe = breaker.before() if breaker is not None else False           # may raise CircuitOpen
    if breaker is None:
        return await _send_unprotected(method, url, params, json_body)
    try:
        resp = await _send_unprotected(method, url, params, json_body)
    except httpx.TransportError:
        breaker.record(False, probe)                                       # unreachable, timed out, reset
        raise
    except BaseException:
        breaker.abandon(probe)                                             # cancelled, or our own bug
        raise
    breaker.record(not (resp.status_code >= 500 or resp.status_code == 429), probe)
    return resp


async def _creditchek_request(
    method: str,
    url: str,
    *,
    params: Optional[dict] = None,
    json_body: Optional[dict] = None,
    cache: bool = True,
) -> UpstreamResponse:
    """The single seam all handlers go through (tests monkeypatch this)."""
    ttl = _cache_ttl() if cache else 0
    if ttl <= 0:
        return await _send(method, url, params, json_body)

    key = _cache_key(method, url, params, json_body)
    hit = _cache.get(key)
    if hit is not None:
        metrics.bump("cache_hits")
        return hit
    metrics.bump("cache_misses")

    # Single-flight: identical concurrent lookups share one upstream call.
    st = _loop_state()
    pending = st.inflight.get(key)
    if pending is not None:
        return copy.deepcopy(await asyncio.shield(pending))

    fut: asyncio.Future = asyncio.get_running_loop().create_future()
    st.inflight[key] = fut
    try:
        resp = await _send(method, url, params, json_body)
        if _cacheable(resp):
            _cache.set(key, resp, ttl)
        fut.set_result(resp)
        return resp
    except asyncio.CancelledError:
        if not fut.done():
            fut.set_result(UpstreamResponse(0, {"error": True, "message": "cancelled"}, ""))
        raise
    except Exception as e:
        if not fut.done():
            fut.set_exception(e)
            fut.exception()  # mark retrieved so asyncio doesn't warn if nobody waits
        raise
    finally:
        st.inflight.pop(key, None)


def _transport_error(e: Exception) -> dict[str, Any]:
    if isinstance(e, CircuitOpen):
        # Nothing was sent, so nothing was billed.
        return _err(f"CreditChek is temporarily unavailable; try again in about {int(e.retry_after) + 1}s",
                    code="upstream_unavailable", retryable=True)
    if isinstance(e, httpx.TimeoutException):
        # Not retryable: the upstream may have processed (and billed) the call.
        return _err(
            "Request timeout - CreditChek took too long to respond",
            code="timeout", retryable=False,
        )
    if isinstance(e, httpx.ConnectError):
        return _err("Could not reach CreditChek", code="unreachable", retryable=True)
    return _err(str(e) or e.__class__.__name__, code="internal", retryable=False)


# ── IDENTITY MATCHING (BVN / NIN) ────────────────────────────────────────────

_FIRST_KEYS = ("firstname", "first_name", "givenname", "given_name")
_MIDDLE_KEYS = ("middlename", "middle_name", "othernames", "other_names")
_LAST_KEYS = ("lastname", "last_name", "surname", "familyname", "family_name")
_DOB_KEYS = ("dateofbirth", "date_of_birth", "dob", "birthdate", "birth_date")
_DOB_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%d %b %Y")


def _find_field(obj: Any, keys: tuple[str, ...], depth: int = 4) -> Optional[str]:
    """First string value stored under any of `keys` (case-insensitive), searched
    through nested dicts. CreditChek's exact field names are not documented in this
    repo, so the candidates above are tolerant guesses: verify against one real
    response and trim the lists."""
    if depth < 0 or not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        if k.lower() in keys and isinstance(v, str) and v.strip():
            return v
    for v in obj.values():
        if isinstance(v, dict):
            found = _find_field(v, keys, depth - 1)
            if found:
                return found
    return None


def _name_tokens(s: str) -> set[str]:
    return set(re.sub(r"[^a-z\s-]", "", s.casefold()).replace("-", " ").split())


def _names_agree(given: str, record: str) -> bool:
    # Records often hold several given names; one shared token is a match.
    return bool(_name_tokens(given) & _name_tokens(record))


def _parse_dob(s: str) -> Optional[str]:
    s = s.strip().split("T")[0]
    for fmt in _DOB_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def build_identity_match(
    record: Any, first_name: Optional[str], last_name: Optional[str], dob: Optional[str]
) -> Optional[dict[str, Any]]:
    """Compare supplied applicant details with the verified record. Each field is
    True / False, or None when the record had nothing to compare against."""
    if not any([first_name, last_name, dob]):
        return None
    out: dict[str, Any] = {}
    if first_name:
        rec = _find_field(record, _FIRST_KEYS)
        # People often go by a middle name, and BVN records list it separately
        # (firstName JOSHUA, middleName IKECHUKWU): a given name matches either.
        middle = _find_field(record, _MIDDLE_KEYS)
        out["first_name"] = (
            None if rec is None else _names_agree(first_name, f"{rec} {middle or ''}")
        )
    if last_name:
        rec = _find_field(record, _LAST_KEYS)
        out["last_name"] = None if rec is None else _names_agree(last_name, rec)
    if dob:
        rec = _find_field(record, _DOB_KEYS)
        rec_dob = _parse_dob(rec) if rec else None
        given_dob = _parse_dob(dob)
        out["dob"] = None if (rec_dob is None or given_dob is None) else rec_dob == given_dob
    comparable = [v for v in out.values() if v is not None]
    out["checked"] = bool(comparable)
    out["matched"] = bool(comparable) and all(comparable)
    return out


# ── KYC HANDLER ──────────────────────────────────────────────────────────────


def _kyc_request(name: str, args: dict[str, Any]) -> tuple[str, Optional[dict], Optional[dict]]:
    """-> (url, query_params, json_body). Raises ValueError with a safe message."""
    base = _base_url()
    verify = f"{base}/identity/verifyData"

    def need(*keys: str) -> list[Any]:
        vals = [args.get(k) for k in keys]
        if not all(vals):
            raise ValueError(f"{', '.join(keys)} required")
        return vals

    if name == "kyc_verify_bvn":
        (bvn,) = need("bvn")
        logger.info("CreditChek BVN verification: %s", mask(bvn))
        return verify, {"bvn": bvn}, None
    if name == "kyc_verify_nin":
        (nin,) = need("nin")
        logger.info("CreditChek NIN verification: %s", mask(nin))
        return verify, {"nin": nin}, None
    if name == "kyc_verify_drivers_license":
        dl, first, last, dob = need("drivers_license", "first_name", "last_name", "dob")
        return verify, None, {
            "drivers_license": dl, "first_name": first, "last_name": last, "dob": dob,
        }
    if name == "kyc_verify_international_passport":
        pp, first, last, dob = need("passport_number", "first_name", "last_name", "dob")
        return verify, None, {
            "passport_number": pp, "first_name": first, "last_name": last, "dob": dob,
        }
    if name == "kyc_verify_cac_rc":
        (rc,) = need("rc_number")
        body = {"rc_number": rc}
        if args.get("company_name"):
            body["company_name"] = args["company_name"]
        return verify, None, body
    if name == "kyc_verify_account_number":
        acct, bank = need("account_number", "bank_code")
        logger.info("CreditChek account verification: %s @ bank %s", mask(acct), bank)
        return f"{base}/identity/account-verification", {
            "account_number": acct, "bank_code": bank,
        }, None
    raise ValueError(f"Unknown KYC tool: {name}")


async def _kyc_intelligent(data: dict[str, Any]) -> dict[str, Any]:
    if not data:
        return _err("customer_data required")
    logger.info("Intelligent verify with keys: %s", sorted(data.keys()))
    who = {k: data.get(k) for k in ("first_name", "last_name", "dob")}
    has_who = all(who.values())

    if data.get("bvn"):
        return await handle_kyc_tool("kyc_verify_bvn", {"bvn": data["bvn"], **who})
    if data.get("nin"):
        return await handle_kyc_tool("kyc_verify_nin", {"nin": data["nin"], **who})
    if data.get("account_number") and data.get("bank_code"):
        return await handle_kyc_tool(
            "kyc_verify_account_number",
            {"account_number": data["account_number"], "bank_code": data["bank_code"]},
        )
    if data.get("drivers_license") and has_who:
        return await handle_kyc_tool(
            "kyc_verify_drivers_license", {"drivers_license": data["drivers_license"], **who}
        )
    if data.get("passport_number") and has_who:
        return await handle_kyc_tool(
            "kyc_verify_international_passport",
            {"passport_number": data["passport_number"], **who},
        )
    if data.get("rc_number"):
        sub = {"rc_number": data["rc_number"]}
        if data.get("company_name"):
            sub["company_name"] = data["company_name"]
        return await handle_kyc_tool("kyc_verify_cac_rc", sub)
    return _err("No valid identifier found in customer_data")


async def handle_kyc_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "kyc_intelligent_verify":
        return await _kyc_intelligent(args.get("customer_data") or {})
    try:
        url, params, body = _kyc_request(name, args)
    except ValueError as e:
        return _err(str(e), code="invalid_input", retryable=False)

    try:
        resp = await _creditchek_request("POST", url, params=params, json_body=body)
    except Exception as e:
        logger.error("KYC call failed for %s: %s", name, e)
        return _transport_error(e)

    result = resp.body
    if not isinstance(result, dict):
        logger.error("KYC %s: non-JSON/unexpected response (HTTP %s)", name, resp.status_code)
        code, retryable = _http_failure(resp.status_code)
        return _err(
            "Unexpected response format from CreditChek",
            status_code=resp.status_code, code=code, retryable=retryable,
        )
    if result.get("status") is True:
        out = dict(result)  # full CreditChek envelope, unchanged for existing callers
        if name in ("kyc_verify_bvn", "kyc_verify_nin"):
            match = build_identity_match(
                result.get("data", result),
                args.get("first_name"), args.get("last_name"), args.get("dob"),
            )
            if match is not None:
                out["identity_match"] = match
                if match["checked"] and not match["matched"]:
                    logger.warning("%s: supplied details do not match the record", name)
        return out
    logger.warning("KYC %s rejected: %s", name, result.get("message"))
    # The provider answered and said no (bad BVN, record not found...): final.
    return _err(
        result.get("message", "Unknown error from CreditChek"),
        details=result, code="rejected", retryable=False,
    )


# ── CREDIT BUREAU HANDLER ────────────────────────────────────────────────────

# tool -> (path under /credit, argument name, query-param name)
_CREDIT_ROUTES = {
    "credit_crc_individual": ("crc", "bvn", "bvn"),
    "credit_registry_individual": ("credit-registry", "bvn", "bvn"),
    "credit_firstcentral_individual": ("first-central", "bvn", "bvn"),
    "credit_crc_sme": ("sme/crc", "rc_number", "business_reg_no"),
    "credit_firstcentral_sme": ("sme/first-central", "rc_number", "business_reg_no"),
    "credit_sme_premium": ("sme/premium", "rc_number", "business_reg_no"),
}

_CREDIT_HTTP_ERRORS = {
    400: "Bad Request - the subject may not exist in this bureau's database",
    401: "Authentication failed - check CREDITCHEK_TOKEN",
    403: "Access forbidden - your API plan may not include this bureau",
}


async def _bureau_fanout(subject: dict[str, Any]) -> dict[str, Any]:
    """Query every relevant bureau concurrently. Individual bureaus when a BVN is
    present, SME bureaus when an RC number is present."""
    jobs: list[tuple[str, str, dict[str, Any]]] = []
    if bvn := subject.get("bvn"):
        jobs += [
            ("crc", "credit_crc_individual", {"bvn": bvn}),
            ("registry", "credit_registry_individual", {"bvn": bvn}),
            ("firstcentral", "credit_firstcentral_individual", {"bvn": bvn}),
        ]
    if rc := subject.get("rc_number"):
        jobs += [
            ("crc_sme", "credit_crc_sme", {"rc_number": rc}),
            ("firstcentral_sme", "credit_firstcentral_sme", {"rc_number": rc}),
        ]

    outcomes = await asyncio.gather(
        *(handle_credit_tool(tool, a) for _, tool, a in jobs), return_exceptions=True
    )
    results, failed = [], []
    for (label, _, _), out in zip(jobs, outcomes):
        if isinstance(out, BaseException):
            failed.append({"bureau": label, "error": str(out)})
        elif isinstance(out, dict) and out.get("error"):
            failed.append({
                "bureau": label,
                "error": out.get("message", "error"),
                "code": out.get("code"),
                "retryable": out.get("retryable"),
            })
        else:
            results.append({"bureau": label, "data": out})
    return {
        "bureaus_queried": len(results),   # successful bureaus (same meaning as before)
        "bureaus_failed": len(failed),
        "results": results,
        "failed": failed,
        "aggregated": True,
    }


async def handle_credit_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "credit_intelligent_bureau_check":
        return await _bureau_fanout(args.get("subject_data") or {})

    route = _CREDIT_ROUTES.get(name)
    if route is None:
        return _err(f"Unknown credit tool: {name}", code="unknown_tool", retryable=False)
    path, arg_name, param_name = route
    value = args.get(arg_name)
    if not value:
        return _err(f"{arg_name} required", code="invalid_input", retryable=False)

    url = f"{_base_url()}/credit/{path}"
    logger.info("Bureau lookup %s: %s", name, mask(value))
    try:
        resp = await _creditchek_request("GET", url, params={param_name: value})
    except Exception as e:
        logger.error("Bureau call failed for %s: %s", name, e)
        return _transport_error(e)

    if resp.status_code != 200:
        logger.error("Bureau %s HTTP %s: %s", name, resp.status_code, resp.text[:200])
        code, retryable = _http_failure(resp.status_code)
        return _err(
            _CREDIT_HTTP_ERRORS.get(resp.status_code, f"HTTP {resp.status_code}: {resp.text}"),
            status_code=resp.status_code,
            details=resp.text,
            code=code,
            retryable=retryable,
        )

    result = resp.body
    if result is None:
        return _err("Invalid JSON from API", raw_response=resp.text,
                    code="upstream_error", retryable=False)
    if not isinstance(result, dict):
        return _err(f"Unexpected response type: {type(result).__name__}",
                    raw_response=str(result)[:500], code="upstream_error", retryable=False)

    if result.get("error") is True:
        return _err(result.get("message", "Unknown error from bureau"),
                    details=result, code="rejected", retryable=False)
    if result.get("status") is True:
        return result.get("data", result)  # unwrapped, as before
    if "score" in result or "creditScore" in result or "data" in result:
        return result  # FirstCentral-style payload without the status wrapper
    logger.warning("Bureau %s: unknown response format, returning as-is", name)
    return result


# ── RECOVAPRO HANDLER ────────────────────────────────────────────────────────

_RECOVAPRO_TOOLS = {
    "recovapro_verify_mandate",
    "recovapro_get_mandate_details",
    "recovapro_check_mandate_status",
}


async def handle_recovapro_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name not in _RECOVAPRO_TOOLS:
        return _err(f"Unknown Recovapro tool: {name}", code="unknown_tool", retryable=False)
    mandate_id = arguments.get("mandate_id") or arguments.get("mandateId")
    if not mandate_id:
        return _err("mandate_id required", code="invalid_input", retryable=False)

    try:
        # Mandate state is live (balances, next debit): never cached.
        resp = await _creditchek_request(
            "POST",
            f"{_base_url()}/recova/consent/business/get-mandate",
            json_body={"mandateId": mandate_id},
            cache=False,
        )
    except Exception as e:
        return _transport_error(e)

    data = resp.body if isinstance(resp.body, dict) else None
    if resp.status_code != 200 or data is None:
        reason = (data or {}).get("message") if data else None
        code, retryable = _http_failure(resp.status_code)
        return _err(
            reason or "Mandate not found or access denied",
            status_code=resp.status_code,
            raw=data if data is not None else resp.text,
            code=code,
            retryable=retryable,
        )

    # Current responses wrap the mandate: {"status": true, "data": {"status": "active", ...}}
    # (the outer status is the envelope's, the mandate's own lives inside data).
    # The older flat shape is still handled.
    if data.get("status") is False:
        return _err(data.get("message") or "Mandate not found or access denied",
                    code="not_found", retryable=False)
    if isinstance(data.get("data"), dict):
        data = data["data"]

    status = data.get("status")
    if name == "recovapro_check_mandate_status":
        return {
            "success": True,
            "mandate_id": mandate_id,
            "status": status,
            "is_active": status == "active",
            "next_debit_date": data.get("nextDebitDate"),
        }

    borrower = data.get("borrowerId", {}) or {}
    return {
        "success": True,
        "mandate_id": mandate_id,
        "status": status,
        "is_active": status == "active",
        "outstanding_balance": data.get("outstandingBalance", 0),
        "collected_amount": data.get("collectedAmount", 0),
        "total_amount_due": data.get("totalAmountDue", 0),
        "frequency": data.get("frequency"),
        "next_debit_date": data.get("nextDebitDate"),
        "borrower": {
            "fullname": borrower.get("fullname"),
            "bvn": borrower.get("bvn"),
            "phone": borrower.get("phone"),
            "email": borrower.get("email"),
        },
        "raw_response": data,
    }


# ── INCOME INSIGHT HANDLER ───────────────────────────────────────────────────
#
# Reads CreditChek's "Get Existing Income Insights":
#     GET {base}/income/insight-data/{borrowerId}      (header: token)
# i.e. insights already computed from a borrower's statements. Nothing is uploaded
# or recomputed here (POST /income/api/process-income is a different, heavier call).
#
# The subject is ALWAYS client.subscriber_handle, set by auth for one run. The
# resolver (CreditCliq's own store) maps that handle to CreditChek's borrowerId, so
# an agent never sends or sees a BVN or a borrowerId. Register one at startup with
# set_income_resolver(). Consent is NOT checked here: execute_tool has already
# required the subscriber's income_spending consent (see CONSENT).


class IncomeSubjectResolver(Protocol):
    async def borrower_id_for(self, subscriber_handle: str) -> Optional[str]:
        """CreditChek borrowerId for this subscriber, or None if none is linked."""
        ...


_income_resolver: Optional[IncomeSubjectResolver] = None


def set_income_resolver(resolver: Optional[IncomeSubjectResolver]) -> None:
    global _income_resolver
    _income_resolver = resolver


_INCOME_CLIENTS = frozenset({ClientType.CREDITCLIQ_AGENT, ClientType.INTERNAL})
_BORROWER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")   # it goes into a URL path


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v.replace(",", ""))
        except ValueError:
            return None
    if not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        return None
    return round(float(v), 4)


def _norm_key(k: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(k).lower())


def _find_value(obj: Any, keys: frozenset[str], depth: int = 4) -> Any:
    """First value stored under any of `keys` (compared case- and punctuation-
    insensitively), searched through nested dicts."""
    if depth < 0 or not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        if _norm_key(k) in keys and v is not None:
            return v
    for v in obj.values():
        if isinstance(v, dict):
            found = _find_value(v, keys, depth - 1)
            if found is not None:
                return found
    return None


# Field names below were taken from a real "existing insight data" response
# (everything of interest sits in data.EDTI; amounts arrive as numeric STRINGS and
# missing values as the string "null"). Assumptions still to confirm with the
# income team: eligibleAmount IS the "recommended loan amount", and the docs'
# "Debt Burden Ratio" is the EDTI pair (annual_edti / average_monthly_edti).
_INSIGHT_KEYS: dict[str, frozenset[str]] = {
    "average_monthly_income": frozenset({"averagemonthlyincome", "avgmonthlyincome"}),
    "total_received": frozenset({"totalmoneyreceive", "totalmoneyreceived", "totalreceived"}),
    "total_spent": frozenset({"totalmoneyspent", "totalspent"}),
    "estimated_monthly_recurring_expenses": frozenset({
        "averagemonthlyrecurringdebtexpenses", "estimatedmonthlyrecurringexpenses",
        "monthlyrecurringexpenses"}),
    "average_monthly_balance": frozenset({"averagemonthlybalance"}),
    "number_of_active_months": frozenset({"numberofactivemonths"}),
    "average_monthly_edti": frozenset({"averagemonthlyedti"}),
    "annual_edti": frozenset({"annualedti"}),
    "recommended_loan_amount": frozenset({"eligibleamount", "recommendedloanamount"}),
}
_BALANCE_KEYS = frozenset({
    "balance", "monthlyseatingbalance", "monthlysittingbalance", "monthlyclosingbalance",
    "monthlybalance", "monthlybalances", "monthlyclosingbalances", "seatingbalance",
})
# spendingAnalysis keys are a closed set, each holding a one-element list (period total).
_SPENDING_KEYS = {
    "atm": "atm", "airtime": "airtime", "transfers": "transfers", "party": "party",
    "gambling": "gambling", "titheoffering": "tithe_offering", "rent": "rent", "tv": "tv",
    "investment": "investment", "loans": "loans", "education": "education",
    "transport": "transport", "electricity": "electricity", "tax": "tax",
}
_PERIOD_KEYS = frozenset({"month", "period", "date", "name", "label"})
_AMOUNT_KEYS = frozenset({"balance", "amount", "closingbalance", "value", "seatingbalance", "sittingbalance"})
_PERIOD_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _/:.-]{0,23}$")


def _monthly_balances(v: Any) -> list[dict[str, Any]]:
    if isinstance(v, dict):
        items: list[Any] = [{"period": k, "amount": a} for k, a in v.items()]
    elif isinstance(v, list):
        items = v
    else:
        return []
    out = []
    for it in items[:36]:
        if not isinstance(it, dict):
            continue
        period = next((x for k, x in it.items() if _norm_key(k) in _PERIOD_KEYS and isinstance(x, str)), None)
        amount = next((n for k, x in it.items()
                       if _norm_key(k) in _AMOUNT_KEYS and (n := _num(x)) is not None), None)
        if period and _PERIOD_LABEL.match(period) and amount is not None:
            out.append({"period": period, "amount": amount})
    return out


def _spending_by_category(v: Any) -> dict[str, float]:
    if not isinstance(v, dict):
        return {}
    out: dict[str, float] = {}
    for k, x in v.items():
        name = _SPENDING_KEYS.get(_norm_key(k))
        if name is None:          # unknown categories are dropped, not passed through
            continue
        nums = [n for n in (_num(i) for i in (x if isinstance(x, list) else [x])) if n is not None]
        if nums:
            out[name] = round(sum(nums), 4)
    return out


def _map_income_insight(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Rebuild the result from known metrics only, typed as numbers. Returns None
    when the payload holds none of them (shape not recognised)."""
    facts = {name: _num(_find_value(payload, keys)) for name, keys in _INSIGHT_KEYS.items()}
    balances = _monthly_balances(_find_value(payload, _BALANCE_KEYS))
    spending = _spending_by_category(_find_value(payload, frozenset({"spendinganalysis"})))
    if all(v is None for v in facts.values()) and not balances and not spending:
        return None
    return {"success": True, **facts, "monthly_balances": balances,
            "spending_by_category": spending}


async def handle_income_tool(
    name: str, args: dict[str, Any], client: ClientContext
) -> dict[str, Any]:
    if name != "income_get_insight":
        return _err(f"Unknown income tool: {name}", code="unknown_tool", retryable=False)
    if client.client_type not in _INCOME_CLIENTS:
        return _err("This client type may not read income data",
                    code="not_permitted", retryable=False)
    handle = client.subscriber_handle
    if not handle:
        return _err("This token is not bound to a subscriber",
                    code="no_subscriber", retryable=False)
    resolver = _income_resolver
    if resolver is None:
        return _err("Income data source is not configured",
                    code="not_configured", retryable=False)

    try:
        borrower_id = await resolver.borrower_id_for(handle)
    except Exception:
        logger.exception("Income resolver failed")
        return _err("Income data source failed", code="upstream_error", retryable=True)
    if not borrower_id or not _BORROWER_ID.match(str(borrower_id)):
        return _err("No income profile is linked for this subscriber",
                    code="not_found", retryable=False)

    logger.info("Income insight lookup: subscriber %s borrower %s", mask(handle), mask(borrower_id))
    try:
        resp = await _creditchek_request("GET", f"{_base_url()}/income/insight-data/{borrower_id}")
    except Exception as e:
        logger.error("Income insight call failed: %s", type(e).__name__)
        return _transport_error(e)

    if resp.status_code != 200 or not isinstance(resp.body, dict):
        code, retryable = _http_failure(resp.status_code)
        return _err("Income insight lookup failed", status_code=resp.status_code,
                    code=code, retryable=retryable)
    if resp.body.get("status") is False:
        return _err(resp.body.get("message") or "Income insight request rejected",
                    code="rejected", retryable=False)
    facts = _map_income_insight(resp.body)
    if facts is None:
        # Key NAMES only, never values: enough to extend _INSIGHT_KEYS.
        logger.warning("Income insight payload not recognised; top-level keys: %s",
                       sorted(map(str, resp.body))[:20])
        return _err("Unrecognised income insight payload", code="upstream_error", retryable=False)
    return facts