"""Shared basics (config, metrics, trace context), client contract and scopes, OAuth issuer / discovery / checker, run grants.

Part of the CreditChek MCP server package (split from the original single-file mcp.py).
See __init__.py for the environment variables.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
import weakref
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Optional, Protocol
import jwt  
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from opentelemetry import trace as ot_trace

load_dotenv()

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/mcp", tags=["mcp"])


# ── CONFIG (read at call time so tests and hot config changes work) ──────────


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() not in {"0", "false", "no", ""}


def _base_url() -> str:
    return os.getenv("CREDITCHEK_BASE_URL", "https://api.creditchek.africa/v1").rstrip("/")


def _verify_tls() -> bool:
    return _env_bool("CREDITCHEK_VERIFY_TLS", True)


def _cache_ttl() -> int:
    return _env_int("MCP_CACHE_TTL_SECONDS", 600)


# ── LOG HYGIENE ──────────────────────────────────────────────────────────────


def mask(value: Any, keep: int = 2) -> str:
    """12345678901 -> 12*******01. Short values are fully masked."""
    s = str(value or "")
    if len(s) <= keep * 2:
        return "*" * len(s)
    return s[:keep] + "*" * (len(s) - keep * 2) + s[-keep:]


def _err(message: str, **extra: Any) -> dict[str, Any]:
    """The one error shape every handler returns.

    Callers should pass ``code`` (a stable machine-readable string) and
    ``retryable`` (True only when repeating the identical call could succeed
    and cannot double-bill). Clients branch on those, never on the message."""
    return {"error": True, "message": message, **extra}


def _http_failure(status: int) -> tuple[str, bool]:
    """HTTP status from CreditChek -> (code, retryable)."""
    if status == 429:
        return "rate_limited", True
    if status in (401,):
        return "auth", False
    if status == 403:
        return "forbidden", False
    if status in (400, 404):
        return "not_found", False
    if status >= 500:
        return "upstream_error", True
    return "upstream_error", False




# ── CLIENT CONTEXT (shared contract) ─────────────────────────────────────────
#
# Auth FILLS this in from a verified token. Policy, redaction, the tenant
# catalogue and audit only READ it. Nothing downstream should look at the raw
# token or at BusinessContext (only the legacy decoder still builds one).


class ClientType(str, Enum):
    """Caller kinds, named as in the architecture's OAuth table."""

    CODING_AGENT = "coding_agent"          # coding agents and IDEs
    HOSTED_AGENT = "hosted_agent"          # hosted agents and CI
    CREDITCLIQ_AGENT = "creditcliq_agent"  # CreditCliq agents (workload identity)
    STAFF = "staff"                        # staff with approved access
    APP_BACKEND = "app_backend"            # CreditChek/CreditCliq backends that record a person's
                                           # confirmation; they hold confirm:issue and call no tools
    INTERNAL = "internal"                  # trusted in-process code (enrich.py)


class RedactionProfile(str, Enum):
    """Columns of the architecture's redaction table, plus INTERNAL."""

    CODING_AGENT = "coding_agent"
    AUTOMATED_AGENT = "automated_agent"
    STAFF = "staff"
    INTERNAL = "internal"                  # sees what the pipeline needs, unredacted


REDACTION_PROFILE_FOR: dict[ClientType, RedactionProfile] = {
    ClientType.CODING_AGENT: RedactionProfile.CODING_AGENT,
    ClientType.HOSTED_AGENT: RedactionProfile.AUTOMATED_AGENT,
    ClientType.CREDITCLIQ_AGENT: RedactionProfile.AUTOMATED_AGENT,
    ClientType.STAFF: RedactionProfile.STAFF,
    ClientType.APP_BACKEND: RedactionProfile.AUTOMATED_AGENT,    # strictest; it sees no tool anyway
    ClientType.INTERNAL: RedactionProfile.INTERNAL,
}


class ClientContext(BaseModel):
    client_id: str                          # which registered client this is
    client_type: ClientType                 # drives the redaction profile
    tenant_id: str                          # CreditCliq, a lender, ...
    environment: Literal["sandbox", "live"] = "sandbox"
    scopes: list[str] = Field(default_factory=list)  # SCOPES for OAuth; tool names or "*" for legacy
    audience: str = "creditchek-mcp"        # server the token was issued for
    subscriber_handle: Optional[str] = None  # CreditCliq agents: the one subscriber
    run_id: Optional[str] = None             # ...and the one run
    # The tools THIS agent may call, from its registry entry, signed into its token. None
    # means no per-tool limit (scopes alone narrow it): legacy tokens and clients registered
    # before allowed_tools existed. A paid tool that runs unattended needs an explicit list.
    tools: Optional[list[str]] = None
    # What the subscriber's PLAN allows, signed into the token from a run grant (CreditCliq
    # agents only). `scopes` above are already narrowed to the plan; `plan` is for the audit
    # trail. `bureaus` is the list of bureau codes the plan may read or pull; None = no limit.
    plan: Optional[str] = None
    bureaus: Optional[list[str]] = None
    expires_at: datetime

    @property
    def redaction_profile(self) -> RedactionProfile:
        return REDACTION_PROFILE_FOR[self.client_type]

    def can_call(self, tool_name: str) -> bool:
        return ("*" in self.scopes or tool_name in self.scopes
                or TOOL_SCOPE.get(tool_name) in self.scopes)


# ── SCOPES (what a token can be granted) ─────────────────────────────────────
#
# Scopes name a CAPABILITY, not a tool, so tools can be added or renamed without
# re-issuing tokens, and a tenant can be given "income:read" without learning the
# tool catalogue. Every tool needs exactly one scope (TOOL_SCOPE); a tool with no
# entry is denied to everyone but trusted in-process code. No wildcards.
# Legacy business tokens still carry tool names or "*"; both keep working until
# MCP_ALLOW_LEGACY_TOKENS is switched off. OAuth tokens may carry only these.

SCOPES: dict[str, str] = {
    "identity:verify": "Verify BVN, NIN, bank account, driver's licence, passport and CAC records",
    "credit:read": "Pull credit-bureau reports (billed per pull, quota applies)",
    "income:read": "Read income insight for the one subscriber the token is bound to",
    "recovapro:status": "Check RecovaPRO mandate status (no borrower details)",
    "recovapro:read": "Read RecovaPRO mandate details, including borrower details",
    "subscriber:read": "Read the plan and cycle context of the one subscriber the token is bound to",
    "credit:pull": "Pull the subscriber's score from a bureau on their cycle date (billed per pull; the scheduled monthly review only)",
    "credit:refresh": "Request a paid refresh of the subscriber's bureau report (a person must confirm each one)",
    "repayment:propose": "Propose pausing the subscriber's collections (a person must confirm each one)",
    "credit:facts": "Read STORED credit facts and prepared answers for the one subscriber the token is bound to (no bureau pull, no charge)",
    "knowledge:read": "Search approved credit guidance (no personal data)",
    "repayment:read": "Read the repayment schedule and collection log of the one subscriber the token is bound to",
    "recommendation:read": "Read the recommendation history of the one subscriber the token is bound to",
    "recommendation:write": "Save one recommendation DRAFT for the one subscriber the token is bound to (never publishes)",
    "mcp:admin": "Operational endpoints such as /mcp/metrics (not for CreditCliq agents)",
    "confirm:issue": "Mint confirmation tokens for a person's approval (app backends only)",
    "run:grant": "Grant one agent run access to one subscriber (app backends only)",
}
_BACKEND_SCOPES = frozenset({"confirm:issue", "run:grant"})
PUBLIC_SCOPES = tuple(sorted(s for s in SCOPES if s not in ("mcp:admin", *_BACKEND_SCOPES)))

TOOL_SCOPE: dict[str, str] = {
    **{t: "identity:verify" for t in (
        "kyc_verify_bvn", "kyc_verify_nin", "kyc_verify_account_number",
        "kyc_verify_drivers_license", "kyc_verify_international_passport",
        "kyc_verify_cac_rc", "kyc_intelligent_verify")},
    **{t: "credit:read" for t in (
        "credit_crc_individual", "credit_registry_individual", "credit_firstcentral_individual",
        "credit_crc_sme", "credit_firstcentral_sme", "credit_sme_premium",
        "credit_intelligent_bureau_check")},
    "income_get_insight": "income:read",
    "income.get_insight_summary": "income:read",       # alias, same handler (agent_tools.TOOL_ALIASES)
    # Agent-facing, subject-from-token tools (agent_tools.py)
    "subscriber.get_cycle_context": "subscriber:read",
    "credit.pull_score": "credit:pull",
    "credit.request_refresh": "credit:refresh",
    "repayment.propose_pause": "repayment:propose",
    "credit.get_snapshot_diff": "credit:facts",
    "credit.get_answer_pack": "credit:facts",
    "knowledge.search": "knowledge:read",
    "repayment.get_schedule": "repayment:read",
    "repayment.get_collection_log": "repayment:read",
    "recommendation.get_history": "recommendation:read",
    "recommendation.create_draft": "recommendation:write",
    "recovapro_check_mandate_status": "recovapro:status",
    "recovapro_verify_mandate": "recovapro:read",
    "recovapro_get_mandate_details": "recovapro:read",
}


_PLAN_RE = re.compile(r"^[a-z0-9_-]{1,32}$")          # same shape as plan in cycle_context
BUREAU_CODES = ("CRC", "FIRSTCENTRAL", "CREDIT_REGISTRY")   # keep in step with agent_tools.BUREAUS


def _clean_bureaus(value: Any) -> Optional[list[str]]:
    """A validated, upper-cased, de-duplicated bureau list, or None when absent.
    Raises ValueError with a safe message."""
    if value is None:
        return None
    if not isinstance(value, list) or not value or len(value) > len(BUREAU_CODES):
        raise ValueError("bureaus must be a non-empty list of bureau codes")
    out: list[str] = []
    for b in value:
        code = b.strip().upper() if isinstance(b, str) else ""
        if code not in BUREAU_CODES:
            raise ValueError("bureaus may contain only: " + ", ".join(BUREAU_CODES))
        if code not in out:
            out.append(code)
    return out


def scopes_problem(client_type: ClientType, scopes: list[str]) -> Optional[str]:
    """Why this scope list may not be issued or accepted, or None if it is fine."""
    if "*" in scopes:
        return "wildcard scopes are not accepted"
    unknown = [x for x in scopes if x not in SCOPES]
    if unknown:
        return "unknown scope"
    if client_type is ClientType.CREDITCLIQ_AGENT and "mcp:admin" in scopes:
        return "this client type cannot hold mcp:admin"
    if client_type is ClientType.APP_BACKEND:
        if set(scopes) - _BACKEND_SCOPES:
            return "an app backend may hold only confirm:issue and run:grant"
    elif _BACKEND_SCOPES & set(scopes):
        return "only app backends may hold confirm:issue or run:grant"
    return None


def internal_context(business_id: Optional[str] = None) -> ClientContext:
    """Context for trusted in-process callers (the pipeline). Never built from a token."""
    return ClientContext(
        client_id="internal",
        client_type=ClientType.INTERNAL,
        tenant_id=business_id or "_internal",
        environment="live",
        scopes=["*"],
        audience=_expected_audience(),
        expires_at=datetime.max.replace(tzinfo=timezone.utc),
    )


def context_from_legacy(b: "BusinessContext") -> ClientContext:
    """STOPGAP until OAuth: map today's business token onto ClientContext.
    The OAuth work replaces this function, nothing else."""
    scopes = list(b.allowed_tools)
    admin = b.is_admin
    if admin and not _env_bool("MCP_ALLOW_WILDCARD_SCOPES", False):
        # No wildcard scopes (architecture). A legacy "*" token used to become an all-powerful
        # staff admin; unless the rollback switch is on it now keeps only the tools it names.
        admin, scopes = False, [t for t in scopes if t != "*"]
    return ClientContext(
        client_id=b.business_id,
        client_type=ClientType.STAFF if admin else ClientType.HOSTED_AGENT,
        tenant_id=b.business_id,
        environment="live",
        scopes=scopes,
        audience=_expected_audience(),   # legacy tokens carry none
        expires_at=b.expires_at,
    )


# ── AUTHENTICATION & AUTHORISATION ───────────────────────────────────────────


class AuthError(Exception):
    pass


class BusinessContext(BaseModel):
    """Identity and permissions decoded from a signed business token."""

    business_id: str
    business_name: str = ""
    allowed_tools: list[str] = Field(default_factory=list)  # "*" means all
    expires_at: datetime

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) > self.expires_at

    def can_call(self, tool_name: str) -> bool:
        return "*" in self.allowed_tools or tool_name in self.allowed_tools

    @property
    def is_admin(self) -> bool:
        return "*" in self.allowed_tools


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def issue_business_token(
    business_id: str,
    business_name: str,
    allowed_tools: list[str],
    ttl_seconds: int = 3600,
    secret: Optional[str] = None,
) -> str:
    """Mint an HS256 token. Run from an admin script, never from a request path."""
    secret = secret or os.getenv("BUSINESS_TOKEN_SECRET")
    if not secret:
        raise ValueError("BUSINESS_TOKEN_SECRET not set")
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    payload = _b64url_encode(
        json.dumps(
            {
                "business_id": business_id,
                "business_name": business_name,
                "allowed_tools": allowed_tools,
                "exp": int(time.time()) + ttl_seconds,
            }
        ).encode()
    )
    sig = hmac.new(secret.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def decode_business_token(token: str, secret: str) -> BusinessContext:
    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
        header = json.loads(_b64url_decode(header_b64))
        payload = json.loads(_b64url_decode(payload_b64))
        given_sig = _b64url_decode(sig_b64)
    except Exception:
        raise AuthError("malformed token")

    if header.get("alg") != "HS256":
        raise AuthError("unsupported token algorithm")

    expected = hmac.new(
        secret.encode(), f"{header_b64}.{payload_b64}".encode(), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(expected, given_sig):
        raise AuthError("invalid token signature")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        raise AuthError("token has no expiry")
    if exp < time.time():
        raise AuthError("token expired")
    if not payload.get("business_id"):
        raise AuthError("token has no business_id")

    allowed = payload.get("allowed_tools")
    return BusinessContext(
        business_id=str(payload["business_id"]),
        business_name=str(payload.get("business_name", "")),
        # A token that omits allowed_tools gets nothing, not everything.
        allowed_tools=[str(t) for t in allowed] if isinstance(allowed, list) else [],
        expires_at=datetime.fromtimestamp(exp, tz=timezone.utc),
    )


class _RateLimiter:
    """Sliding-window limiter. In-process: with N workers the effective limit is N x the
    setting (the Redis step). Keys are bounded: expired ones are swept, and past max_keys the
    least recently used are dropped, so attacker-chosen keys cannot grow memory without limit."""

    def __init__(self, window: float = 60.0, max_keys: int = 50_000):
        self.window = window
        self.max_keys = max_keys
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _trim(self, q: "deque[float]", now: float) -> None:
        while q and now - q[0] > self.window:
            q.popleft()

    def _sweep(self, now: float) -> None:
        for key in [k for k, q in self._hits.items() if not q or now - q[-1] > self.window]:
            del self._hits[key]
        if len(self._hits) > self.max_keys:          # still full inside one window: drop the stalest 10%
            stale = sorted(self._hits, key=lambda k: self._hits[k][-1])[: max(1, self.max_keys // 10)]
            for key in stale:
                del self._hits[key]

    def check_all(self, checks: list[tuple[str, int]], cost: int = 1) -> Optional[float]:
        """ALL-or-nothing: records `cost` hits on every key, or on none. Returns None when
        allowed, else the seconds until a retry could succeed."""
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > self.max_keys:
                self._sweep(now)
            denied: Optional[float] = None
            queues = []
            for key, limit in checks:
                q = self._hits[key]
                self._trim(q, now)
                queues.append(q)
                if len(q) + cost > limit:
                    need = len(q) + cost - limit
                    wait = (q[need - 1] + self.window - now) if 0 < need <= len(q) else self.window
                    denied = max(denied or 0.0, wait)
            if denied is not None:
                return max(1.0, denied)
            for q in queues:
                q.extend([now] * cost)
            return None

    def allow(self, key: str, limit: int, cost: int = 1) -> bool:
        return self.check_all([(key, limit)], cost) is None

    def blocked(self, key: str, limit: int) -> bool:
        """Peek: has this key already used `limit` hits in the window? Records nothing."""
        now = time.monotonic()
        with self._lock:
            q = self._hits.get(key)
            if not q:
                return False
            self._trim(q, now)
            return len(q) >= limit

    def record(self, key: str, cost: int = 1) -> None:
        """Count hits without checking (used for FAILED sign-ins, so good traffic never counts)."""
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > self.max_keys:
                self._sweep(now)
            self._hits[key].extend([now] * cost)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_rate_limiter = _RateLimiter()


def _client_ip(request: Request) -> str:
    """The caller's address. Behind a load balancer every request comes from the balancer, so
    MCP_TRUSTED_PROXY_HOPS (default 0) says how many trusted proxies append to X-Forwarded-For;
    the address they saw is that many entries from the RIGHT. Entries further left are
    client-supplied and ignored."""
    hops = _env_int("MCP_TRUSTED_PROXY_HOPS", 0)
    if hops > 0:
        parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(parts) >= hops:
            return parts[-hops][:64]
    return request.client.host if request.client else "unknown"


def _tool_rate_checks(client: ClientContext) -> list[tuple[str, int]]:
    """Limits for one tool call. A CreditCliq agent is ONE identity serving every subscriber, so
    each subscriber gets its own allowance and the agent as a whole gets a high ceiling. An app
    backend issues a run grant or confirmation per run, so it has its own, larger limit."""
    per_min = _env_int("MCP_RATE_LIMIT_PER_MIN", 60)
    if client.subscriber_handle:
        return [(f"sub:{client.client_id}:{client.subscriber_handle}", per_min),
                (f"client:{client.client_id}", _env_int("MCP_RATE_LIMIT_AGENT_PER_MIN", 6000))]
    if client.client_type is ClientType.APP_BACKEND:
        return [(client.client_id, _env_int("MCP_RATE_LIMIT_BACKEND_PER_MIN", 1200))]
    return [(client.client_id, per_min)]


def _enforce_rate_limit(
    client: ClientContext, cost: int = 1, tools: Optional[list[str]] = None
) -> None:
    from .policy import _audit_http_denial  # back-edge: imported late to avoid a cycle
    wait = _rate_limiter.check_all(_tool_rate_checks(client), cost)
    if wait is not None:
        _audit_http_denial(client, tools or ["*"], "rate_limited")
        raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)})




# ── LIVE MODE AND SHARED REDIS ───────────────────────────────────────────────
#
# "Live" is the default. A process is NOT live only when MCP_ENVIRONMENT=dev (or test), or when
# MCP_OAUTH_DEV_KEYS=true (an ephemeral signing key can never be a live deployment). In live,
# the state that makes limits, stop switches and single-use confirmations true across workers
# must be shared (see policy.deployment_problems), and a CreditCliq agent must have a tool list.
#
# MCP_STATE_BACKEND=redis turns on the shared pieces that live here: the tool-call rate limit and,
# in policy.py, quotas, idempotency, confirmations and stop switches. One Redis client PER EVENT
# LOOP (the pipeline calls execute_tool from worker threads with their own loops).


def _is_live() -> bool:
    mode = os.getenv("MCP_ENVIRONMENT", "").strip().lower()
    if mode in ("dev", "development", "test"):
        return False
    if mode in ("live", "production", "prod"):
        return True
    return not _env_bool("MCP_OAUTH_DEV_KEYS", False)


def shared_state_enabled() -> bool:
    return os.getenv("MCP_STATE_BACKEND", "memory").strip().lower() == "redis"


_redis_factory: Optional[Callable[[], Any]] = None
_redis_clients: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()


def set_shared_redis_factory(factory: Optional[Callable[[], Any]]) -> None:
    """Tests and custom pools: build the per-loop client yourself."""
    global _redis_factory
    _redis_factory = factory
    _redis_clients.clear()


def _shared_redis() -> Any:
    """The Redis client for the running event loop."""
    loop = asyncio.get_running_loop()
    client = _redis_clients.get(loop)
    if client is None:
        if _redis_factory is not None:
            client = _redis_factory()
        else:
            url = os.getenv("REDIS_URL", "").strip()
            if not url:
                raise RuntimeError("REDIS_URL is not set")
            import redis.asyncio as aioredis   # imported here so the server runs without it
            client = aioredis.from_url(url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2)
        _redis_clients[loop] = client
    return client


# Shared tool-call limit: one fixed 60 s window per key, checked and charged in ONE Lua step for
# all keys or none. A fixed window allows up to 2x the limit across a window boundary, which is
# fine for abuse control; the per-worker limiter in _enforce_rate_limit still runs after it.
_RL_SCRIPT = """
local cost = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
for i = 1, #KEYS do
  local cur = tonumber(redis.call('GET', KEYS[i]) or '0')
  if cur + cost > tonumber(ARGV[2 + i]) then return i end
end
for i = 1, #KEYS do
  redis.call('INCRBY', KEYS[i], cost)
  if redis.call('TTL', KEYS[i]) < 0 then redis.call('EXPIRE', KEYS[i], ttl) end
end
return 0
"""
_RL_WINDOW = 60
_rl_degraded_logged = 0.0


async def _shared_rate_check(checks: list[tuple[str, int]], cost: int) -> Optional[float]:
    now = time.time()
    bucket = int(now // _RL_WINDOW)
    r = _shared_redis()
    script = r.register_script(_RL_SCRIPT)
    res = await asyncio.wait_for(
        script(keys=[f"mcp:rl:{k}:{bucket}" for k, _ in checks],
               args=[cost, 2 * _RL_WINDOW, *[limit for _, limit in checks]]),
        _env_int("MCP_RATE_LIMIT_REDIS_TIMEOUT_MS", 200) / 1000)
    return None if int(res) == 0 else max(1.0, _RL_WINDOW - (now % _RL_WINDOW))


async def enforce_rate_limit(
    client: ClientContext, cost: int = 1, tools: Optional[list[str]] = None
) -> None:
    """The limit every HTTP route applies: shared across workers when MCP_STATE_BACKEND=redis,
    then the per-worker limiter. If Redis cannot be reached the per-worker limiter alone applies
    (an abuse limit degrades; spend limits in policy.py fail closed instead)."""
    global _rl_degraded_logged
    from .policy import _audit_http_denial  # back-edge: imported late to avoid a cycle
    if shared_state_enabled():
        try:
            wait = await _shared_rate_check(_tool_rate_checks(client), cost)
        except Exception as e:
            if time.monotonic() - _rl_degraded_logged > 30:
                _rl_degraded_logged = time.monotonic()
                logger.error("Shared rate limit unavailable (%s): using the per-worker limit", type(e).__name__)
        else:
            if wait is not None:
                _audit_http_denial(client, tools or ["*"], "rate_limited")
                raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(int(wait) + 1)})
    _enforce_rate_limit(client, cost, tools)




# ── OAUTH: TOKEN ISSUER (step 1) ─────────────────────────────────────────────
#
# Issues short-lived, audience-bound ES256 access tokens to PRE-REGISTERED
# machine clients: "Hosted agents and CI" and "CreditCliq agents" in the
# architecture's OAuth table. Nothing below reads BusinessContext, and the
# verifier (step 2) only needs two things from this section: the public keys
# and the claim names. If another service ever issues the tokens, replace this
# section and leave the rest alone.
#
# Not here yet (Next / Later in the architecture): authorization code + PKCE,
# the consent screen, refresh tokens, private_key_jwt client auth, Client ID
# Metadata Documents, dynamic registration, RFC 8693 subject-token exchange.
#
# Environment
# -----------
# MCP_OAUTH_ISSUER             issuer URL, the `iss` claim (required)
# MCP_RESOURCE_URI             this server's canonical URI, the `aud` claim (required)
# MCP_SIGNING_KEY_PEM          EC P-256 private key, PEM (literal \n is accepted)
# MCP_SIGNING_KEY_ID           optional `kid`; default is the RFC 7638 thumbprint
# MCP_SIGNING_PREVIOUS_PUBLIC_PEMS  JSON list of retired public keys still in the JWKS
# MCP_OAUTH_DEV_KEYS           "true" generates an ephemeral key (dev only, never prod)
# MCP_OAUTH_CLIENTS_JSON       JSON list of registered clients (see OAuthClient)
# MCP_OAUTH_CLIENTS_FILE       path to the same JSON, used when the variable is unset
# MCP_OAUTH_TOKEN_TTL_SECONDS  default access-token lifetime (default 600, max 900)
# MCP_OAUTH_RATE_LIMIT_PER_MIN token requests per AUTHENTICATED client_id (default 600: a monthly
#                              cycle exchanges one run grant per subscriber)
# MCP_OAUTH_FAILURE_LIMIT_PER_MIN  FAILED sign-ins per IP (default 20) and per client_id+IP (half of
#                              that). Only failures count, and never against another IP, so a
#                              stranger cannot lock a real client out by guessing its client_id
# MCP_TRUSTED_PROXY_HOPS       trusted proxies appending to X-Forwarded-For (default 0 = use the socket)
# (the checker's own settings, MCP_ALLOW_LEGACY_TOKENS and MCP_RESOURCE_METADATA_URL, are listed with it)

OAUTH_TOKEN_TYPE_HEADER = "at+jwt"       # RFC 9068
OAUTH_SIGNING_ALG = "ES256"
OAUTH_MAX_TTL_SECONDS = 900              # architecture: "access tokens last minutes"
OAUTH_MACHINE_CLIENT_TYPES = {ClientType.HOSTED_AGENT, ClientType.CREDITCLIQ_AGENT, ClientType.APP_BACKEND}
_OAUTH_ID_RE = re.compile(r"^[A-Za-z0-9._:\-]{1,128}$")


def _oauth_issuer() -> str:
    return os.getenv("MCP_OAUTH_ISSUER", "").strip().rstrip("/")


def _resource_uri() -> str:
    return os.getenv("MCP_RESOURCE_URI", "").strip().rstrip("/")


# -- signing keys --------------------------------------------------------------


def _int_b64url(n: int, length: int = 32) -> str:
    return _b64url_encode(n.to_bytes(length, "big"))


def _public_jwk(public_key: Any, kid: Optional[str] = None) -> dict[str, str]:
    nums = public_key.public_numbers()
    jwk = {"kty": "EC", "crv": "P-256", "x": _int_b64url(nums.x), "y": _int_b64url(nums.y)}
    # RFC 7638 thumbprint: required members only, sorted, no whitespace.
    thumb = _b64url_encode(
        hashlib.sha256(json.dumps(jwk, sort_keys=True, separators=(",", ":")).encode()).digest()
    )
    return {**jwk, "kid": kid or thumb, "use": "sig", "alg": OAUTH_SIGNING_ALG}


def _load_p256(pem: str, *, private: bool) -> Any:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    data = pem.replace("\\n", "\n").encode()
    key = (serialization.load_pem_private_key(data, password=None) if private
           else serialization.load_pem_public_key(data))
    if not isinstance(key, (ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey)) \
            or key.curve.name != "secp256r1":
        raise ValueError("signing keys must be EC P-256")
    return key


class _KeyRing:
    """The signing key plus any retired public keys still published for rotation.
    Loaded once; call reset() in tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._private: Any = None
        self._kid: Optional[str] = None
        self._jwks: list[dict[str, str]] = []
        self._pub: dict[str, Any] = {}
        self._mac_key: Optional[bytes] = None

    def reset(self) -> None:
        with self._lock:
            self._loaded = False
            self._private = None
            self._kid = None
            self._jwks = []
            self._pub = {}
            self._mac_key = None

    def _load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            from cryptography.hazmat.primitives.asymmetric import ec

            pem = os.getenv("MCP_SIGNING_KEY_PEM", "").strip()
            try:
                if pem:
                    private = _load_p256(pem, private=True)
                elif _env_bool("MCP_OAUTH_DEV_KEYS", False):
                    logger.warning("OAuth: using an EPHEMERAL dev signing key; tokens die on restart")
                    private = ec.generate_private_key(ec.SECP256R1())
                else:
                    private = None
                jwks: list[dict[str, str]] = []
                pub: dict[str, Any] = {}
                if private is not None:
                    current = _public_jwk(private.public_key(), os.getenv("MCP_SIGNING_KEY_ID") or None)
                    self._kid = current["kid"]
                    jwks.append(current)
                    pub[current["kid"]] = private.public_key()
                    for old in json.loads(os.getenv("MCP_SIGNING_PREVIOUS_PUBLIC_PEMS", "[]") or "[]"):
                        old_key = _load_p256(old, private=False)
                        old_jwk = _public_jwk(old_key)
                        jwks.append(old_jwk)
                        pub[old_jwk["kid"]] = old_key
                self._private, self._jwks, self._pub = private, jwks, pub
                if private is not None:
                    from cryptography.hazmat.primitives import serialization
                    der = private.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8,
                                                serialization.NoEncryption())
                    self._mac_key = hashlib.sha256(b"creditchek-mcp/confirm-args/v1" + der).digest()
            except Exception:
                logger.exception("OAuth: signing keys could not be loaded")
                self._private, self._jwks, self._kid, self._pub = None, [], None, {}
            self._loaded = True

    @property
    def ready(self) -> bool:
        self._load()
        return self._private is not None

    def mac(self, data: bytes) -> str:
        """Keyed hash that only this server can compute (so a token never carries a guessable
        hash of a BVN). Rotating the signing key invalidates confirmations still in flight."""
        self._load()
        if self._mac_key is None:
            raise RuntimeError("no signing key")
        return hmac.new(self._mac_key, data, hashlib.sha256).hexdigest()

    def sign(self, claims: dict[str, Any], typ: str = OAUTH_TOKEN_TYPE_HEADER) -> str:
        self._load()
        if self._private is None:
            raise RuntimeError("no signing key")

        return jwt.encode(
            claims, self._private, algorithm=OAUTH_SIGNING_ALG,
            headers={"kid": self._kid, "typ": typ},
        )

    def public_key(self, kid: str) -> Any:
        self._load()
        return self._pub.get(kid)

    def jwks(self) -> dict[str, Any]:
        self._load()
        return {"keys": list(self._jwks)}


_keyring = _KeyRing()


def generate_signing_key_pem() -> str:
    """Admin helper: print once, store in your secret manager as MCP_SIGNING_KEY_PEM."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


# -- client registry -----------------------------------------------------------


class OAuthClient(BaseModel):
    """One pre-registered machine client. Secrets are stored only as SHA-256
    digests (they are long random strings, so a fast hash is fine). Two digests
    may be listed at once so a secret can be rotated without downtime."""

    client_id: str
    client_type: ClientType
    tenant_id: str
    environment: Literal["sandbox", "live"] = "sandbox"
    allowed_scopes: list[str]              # values from SCOPES; never "*"
    secret_sha256: list[str]
    token_ttl_seconds: Optional[int] = None
    disabled: bool = False
    # Tool names this client may call, on top of its scopes. A scope names a capability
    # shared by several tools and several agents; this list is the per-agent contract
    # (the agent's tools.yaml), enforced here. Omit for no per-tool limit.
    allowed_tools: Optional[list[str]] = None


def generate_client_secret() -> tuple[str, str]:
    """Admin helper: returns (secret to give the client once, digest to register)."""
    import secrets

    secret = secrets.token_urlsafe(32)
    return secret, hashlib.sha256(secret.encode()).hexdigest()


class OAuthClientRegistry(Protocol):
    def get(self, client_id: str) -> Optional[OAuthClient]: ...


def _check_tool_list(c: OAuthClient) -> None:
    """Loud, never fatal: a typo in a tool list only ever REMOVES access."""
    if c.allowed_tools is None:
        if c.client_type is ClientType.CREDITCLIQ_AGENT:
            logger.warning("OAuth: CreditCliq agent %s has no allowed_tools; scopes are its only limit", c.client_id)
        return
    for t in c.allowed_tools:
        if t not in TOOL_SCOPE:
            logger.error("OAuth: client %s lists unknown tool %r; it grants nothing", c.client_id, t)
        elif TOOL_SCOPE[t] not in c.allowed_scopes:
            logger.error("OAuth: client %s lists %s but lacks scope %s, so the tool is unusable",
                         c.client_id, t, TOOL_SCOPE[t])


class _EnvClientRegistry:
    """Reads the client list from MCP_OAUTH_CLIENTS_JSON or MCP_OAUTH_CLIENTS_FILE.
    Replace with a database-backed registry when tenant admins register their own."""

    def __init__(self) -> None:
        self._raw: Optional[str] = None
        self._clients: dict[str, OAuthClient] = {}

    def _read(self) -> str:
        raw = os.getenv("MCP_OAUTH_CLIENTS_JSON", "")
        path = os.getenv("MCP_OAUTH_CLIENTS_FILE", "")
        if not raw and path:
            try:
                with open(path, encoding="utf-8") as f:
                    raw = f.read()
            except OSError:
                logger.exception("OAuth: cannot read MCP_OAUTH_CLIENTS_FILE")
        return raw

    def get(self, client_id: str) -> Optional[OAuthClient]:
        raw = self._read()
        if raw != self._raw:
            self._raw, self._clients = raw, {}
            try:
                for item in json.loads(raw or "[]"):
                    try:
                        c = OAuthClient(**item)
                    except Exception:
                        logger.error("OAuth: skipping an invalid client entry")
                        continue
                    if c.client_type not in OAUTH_MACHINE_CLIENT_TYPES:
                        logger.error("OAuth: client %s skipped, type %s cannot use client credentials",
                                     c.client_id, c.client_type.value)
                    elif not c.allowed_scopes or scopes_problem(c.client_type, c.allowed_scopes):
                        logger.error("OAuth: client %s skipped, scopes must be non-empty values from "
                                     "SCOPES (%s)", c.client_id,
                                     scopes_problem(c.client_type, c.allowed_scopes) or "empty")
                    elif not c.secret_sha256:
                        logger.error("OAuth: client %s skipped, no secret registered", c.client_id)
                    elif (c.client_type is ClientType.CREDITCLIQ_AGENT and c.allowed_tools is None
                          and _env_bool("MCP_REQUIRE_AGENT_TOOL_LISTS", _is_live())):
                        logger.error("OAuth: client %s skipped, a CreditCliq agent needs allowed_tools "
                                     "(MCP_REQUIRE_AGENT_TOOL_LISTS is on)", c.client_id)
                    else:
                        _check_tool_list(c)
                        self._clients[c.client_id] = c
            except Exception:
                logger.exception("OAuth: client registry JSON is invalid")
        return self._clients.get(client_id)


_client_registry: OAuthClientRegistry = _EnvClientRegistry()


def set_oauth_client_registry(registry: OAuthClientRegistry) -> None:
    global _client_registry
    _client_registry = registry


# -- minting -------------------------------------------------------------------


def _ttl_for(client: OAuthClient) -> int:
    default = _env_int("MCP_OAUTH_TOKEN_TTL_SECONDS", 600)
    return max(30, min(client.token_ttl_seconds or default, OAUTH_MAX_TTL_SECONDS))


def mint_access_token(
    client: OAuthClient, scopes: list[str], *,
    subscriber_handle: Optional[str] = None, run_id: Optional[str] = None,
    max_ttl: Optional[int] = None, extra_claims: Optional[dict[str, Any]] = None,
    tools: Optional[list[str]] = None,
    plan: Optional[str] = None, bureaus: Optional[list[str]] = None,
) -> tuple[str, int, str]:
    """Returns (jwt, expires_in_seconds, jti). Claim names here are the contract
    the verifier reads in step 2. max_ttl caps the lifetime (a token exchanged from a
    run grant never outlives the grant); extra_claims are informational (granted_by)."""
    now = int(time.time())
    ttl = _ttl_for(client)
    if max_ttl is not None:
        ttl = min(ttl, max_ttl)
    jti = uuid.uuid4().hex
    claims: dict[str, Any] = {
        "iss": _oauth_issuer(),
        "sub": client.client_id,
        "aud": _resource_uri(),
        "iat": now,
        "nbf": now,
        "exp": now + ttl,
        "jti": jti,
        "client_id": client.client_id,
        "client_type": client.client_type.value,
        "tenant_id": client.tenant_id,
        "environment": client.environment,
        "scope": " ".join(scopes),
    }
    if subscriber_handle:
        claims["subscriber_handle"] = subscriber_handle
    if run_id:
        claims["run_id"] = run_id
    if tools is not None:
        claims["tools"] = list(tools)          # the registry's list; the client cannot choose it
    if plan:
        claims["plan"] = plan                  # from a run grant, never from the client's request
    if bureaus is not None:
        claims["bureaus"] = list(bureaus)
    for k, v in (extra_claims or {}).items():
        claims.setdefault(k, v)
    return _keyring.sign(claims), ttl, jti


# -- endpoints -----------------------------------------------------------------

_NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}


def _oauth_error(status: int, error: str, description: str = "",
                 headers: Optional[dict[str, str]] = None) -> JSONResponse:
    body: dict[str, str] = {"error": error}
    if description:
        body["error_description"] = description
    return JSONResponse(body, status_code=status, headers={**_NO_STORE, **(headers or {})})


def _basic_credentials(authorization: Optional[str]) -> Optional[tuple[str, str]]:
    if not authorization or not authorization.lower().startswith("basic "):
        return None
    from urllib.parse import unquote_plus

    try:
        decoded = base64.b64decode(authorization[6:].strip()).decode()
        cid, _, secret = decoded.partition(":")
        return unquote_plus(cid), unquote_plus(secret)   # RFC 6749 2.3.1
    except Exception:
        return None


def _secret_matches(client: Optional[OAuthClient], secret: str) -> bool:
    """Constant-time; an unknown client costs the same as a wrong secret."""
    given = hashlib.sha256(secret.encode()).hexdigest()
    digests = client.secret_sha256 if client else ["0" * 64]
    ok = False
    for d in digests:
        ok |= hmac.compare_digest(d.lower(), given)
    return ok and client is not None and not client.disabled


def _token_audit(event: str, **fields: Any) -> None:
    from .policy import _emit_audit  # back-edge: imported late to avoid a cycle
    _emit_audit({"event": event, **{k: v for k, v in fields.items() if v is not None}})


@router.post("/oauth/token")
async def oauth_token(request: Request):
    """Token endpoint for registered machine clients.

    client_credentials (RFC 6749) for hosted agents and app backends.
    token-exchange (RFC 8693) for CreditCliq agents: they present a run grant from an app
    backend and get a token bound to that one subscriber and one run (architecture: "One
    subscriber, one run"). A CreditCliq agent may not name its own subscriber, and other
    client types may not send one at all."""
    from urllib.parse import parse_qs

    _bind_trace_from_headers(request)
    if not (_oauth_issuer() and _resource_uri() and _keyring.ready):
        return _oauth_error(503, "temporarily_unavailable", "token issuance is not configured")

    ip = _client_ip(request)
    fail_limit = _env_int("MCP_OAUTH_FAILURE_LIMIT_PER_MIN", 20)
    if _rate_limiter.blocked(f"oauth:fail:ip:{ip}", fail_limit):
        return _oauth_error(429, "temporarily_unavailable", "too many failed attempts", {"Retry-After": "30"})

    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    body = await request.body()
    if ctype != "application/x-www-form-urlencoded" or len(body) > 8192:
        return _oauth_error(400, "invalid_request", "send a form-encoded body of at most 8 KB")
    form = {k: v for k, v in parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True).items()}

    def one(name: str) -> Optional[str]:
        vals = form.get(name)
        return vals[0] if vals else None

    grant = one("grant_type")
    if grant not in ("client_credentials", GRANT_TOKEN_EXCHANGE):
        return _oauth_error(400, "unsupported_grant_type",
                            "supported: client_credentials and token-exchange")

    basic = _basic_credentials(request.headers.get("authorization"))
    client_id, secret = basic if basic else (one("client_id") or "", one("client_secret") or "")
    if not client_id or not secret:
        _rate_limiter.record(f"oauth:fail:ip:{ip}")
        return _oauth_error(401, "invalid_client", "client authentication required",
                            {"WWW-Authenticate": 'Basic realm="creditchek-mcp"'})

    fail_keys = (f"oauth:fail:ip:{ip}", f"oauth:fail:{client_id[:100]}:{ip}")
    if _rate_limiter.blocked(fail_keys[1], max(1, fail_limit // 2)):
        return _oauth_error(429, "temporarily_unavailable", "too many failed attempts", {"Retry-After": "30"})

    client = _client_registry.get(client_id)
    if not _secret_matches(client, secret):
        for k in fail_keys:
            _rate_limiter.record(k)
        _token_audit("token.denied", client_id=client_id[:100], reason="invalid_client", ip=ip)
        return _oauth_error(401, "invalid_client", "client authentication failed",
                            {"WWW-Authenticate": 'Basic realm="creditchek-mcp"'})
    assert client is not None

    # Only now, for a client that proved who it is, the per-client ceiling.
    wait = _rate_limiter.check_all([(f"oauth:client:{client.client_id}", _env_int("MCP_OAUTH_RATE_LIMIT_PER_MIN", 600))])
    if wait is not None:
        return _oauth_error(429, "temporarily_unavailable", "too many requests", {"Retry-After": str(int(wait) + 1)})

    resources = form.get("resource", [])
    if any(r.rstrip("/") != _resource_uri() for r in resources):
        _token_audit("token.denied", client_id=client.client_id, reason="invalid_target", ip=ip)
        return _oauth_error(400, "invalid_target", "resource must be this server's URI")

    requested = (one("scope") or "").split()
    scopes = requested or list(client.allowed_scopes)
    if not set(scopes) <= set(client.allowed_scopes):
        _token_audit("token.denied", client_id=client.client_id, reason="invalid_scope", ip=ip)
        return _oauth_error(400, "invalid_scope", "scope not allowed for this client")

    subscriber: Optional[str] = None
    run: Optional[str] = None
    max_ttl: Optional[int] = None
    extra_claims: dict[str, Any] = {}
    plan: Optional[str] = None
    bureaus: Optional[list[str]] = None
    exchanged = grant == GRANT_TOKEN_EXCHANGE

    if exchanged:
        if client.client_type is not ClientType.CREDITCLIQ_AGENT:
            _token_audit("token.denied", client_id=client.client_id, reason="unauthorized_client", ip=ip)
            return _oauth_error(400, "unauthorized_client", "this client cannot use token exchange")
        subject_token = one("subject_token")
        if not subject_token or one("subject_token_type") != RUN_GRANT_TOKEN_TYPE:
            return _oauth_error(400, "invalid_request",
                                "subject_token and subject_token_type (a run grant) are required")
        requested_type = one("requested_token_type")
        if requested_type and requested_type != ACCESS_TOKEN_TYPE_URI:
            return _oauth_error(400, "invalid_request", "only an access token can be requested")
        try:
            claims = verify_run_grant(subject_token, client)
            remaining = int(claims["exp"] - time.time())
            if remaining < 10:
                raise RunGrantDenied("expired")
        except RunGrantDenied as e:
            _token_audit("token.denied", client_id=client.client_id, reason=f"invalid_grant:{e.reason}", ip=ip)
            return _oauth_error(400, "invalid_grant", "the run grant is not valid for this client")
        subscriber, run, max_ttl = claims["sub"], claims["run_id"], remaining
        extra_claims = {"granted_by": claims["granted_by"], "grant_jti": claims["jti"]}
        # The plan decides the scopes: the token gets the client's scopes AND the grant's, never more
        # than either. Asking for a scope the plan lacks is an error, not a silent narrowing.
        plan, bureaus = claims["entitlements"]["plan"], claims["entitlements"]["bureaus"]
        plan_scopes = claims["entitlements"]["scopes"]
        if plan_scopes is not None:
            by_plan = set(plan_scopes)
            if requested and not set(requested) <= by_plan:
                _token_audit("token.denied", client_id=client.client_id, reason="scope_not_in_plan", ip=ip)
                return _oauth_error(400, "invalid_scope", "scope not included in this subscriber's plan")
            scopes = [s for s in scopes if s in by_plan]
            if not scopes:
                _token_audit("token.denied", client_id=client.client_id, reason="plan_has_no_scopes", ip=ip)
                return _oauth_error(400, "invalid_scope", "this subscriber's plan includes none of this client's scopes")
    else:
        subscriber, run = one("subscriber_handle"), one("run_id")
        if client.client_type == ClientType.CREDITCLIQ_AGENT:
            if not _env_bool("MCP_ALLOW_SELF_ASSERTED_SUBJECT", False):
                _token_audit("token.denied", client_id=client.client_id,
                             reason="self_asserted_subject", ip=ip)
                return _oauth_error(400, "unauthorized_client",
                                    "this client must use token exchange with a run grant")
            if not (subscriber and run and _OAUTH_ID_RE.match(subscriber) and _OAUTH_ID_RE.match(run)):
                return _oauth_error(400, "invalid_request",
                                    "subscriber_handle and run_id are required for this client")
        elif subscriber or run:
            return _oauth_error(400, "invalid_request", "this client cannot send subscriber_handle or run_id")

    token, ttl, jti = mint_access_token(client, scopes, subscriber_handle=subscriber, run_id=run,
                                        max_ttl=max_ttl, extra_claims=extra_claims,
                                        tools=client.allowed_tools, plan=plan, bureaus=bureaus)
    _token_audit(
        "token.issued", client_id=client.client_id, client_type=client.client_type.value,
        tenant_id=client.tenant_id, environment=client.environment, scopes=scopes,
        subscriber_handle=subscriber, run_id=run, jti=jti, expires_in=ttl,
        audience=_resource_uri(), ip=ip, grant_type="token-exchange" if exchanged else "client_credentials",
        granted_by=extra_claims.get("granted_by"), grant_jti=extra_claims.get("grant_jti"),
        plan=plan, bureaus=bureaus,
    )
    response = {"access_token": token, "token_type": "Bearer", "expires_in": ttl, "scope": " ".join(scopes)}
    if exchanged:
        response["issued_token_type"] = ACCESS_TOKEN_TYPE_URI
    return JSONResponse(response, headers=_NO_STORE)


@router.get("/oauth/jwks")
async def oauth_jwks():
    """Public signing keys (current plus any retired ones still in rotation)."""
    if not _keyring.ready:
        return _oauth_error(503, "temporarily_unavailable", "token issuance is not configured")
    return JSONResponse(_keyring.jwks(), headers={"Cache-Control": "public, max-age=300"})


# ── OAUTH: DISCOVERY (step 3) ────────────────────────────────────────────────
#
# A client that gets a 401 follows the `resource_metadata` URL in the challenge
# to learn which authorization server to use, then reads that server's metadata
# to find the token endpoint:
#
#   RFC 9728  /.well-known/oauth-protected-resource<path of MCP_RESOURCE_URI>
#   RFC 8414  /.well-known/oauth-authorization-server<path of MCP_OAUTH_ISSUER>
#
# These URLs sit at the HOST ROOT, outside the /mcp prefix, so app/main.py must
# also include the second router:
#
#       from app.mcp import router as mcp_router, well_known_router
#       app.include_router(mcp_router)
#       app.include_router(well_known_router)
#
# (If you cannot touch the root, the same two documents are also served under
# /mcp/.well-known/..., and MCP_RESOURCE_METADATA_URL can point at that.)
#
# scopes_supported lists the capability scopes (SCOPES), never tool names, and
# leaves out mcp:admin.
#
# Extra environment
# -----------------
# MCP_OAUTH_TOKEN_URL   token endpoint URL   (default: MCP_RESOURCE_URI + /oauth/token)
# MCP_OAUTH_JWKS_URL    JWKS URL             (default: MCP_RESOURCE_URI + /oauth/jwks)

from urllib.parse import urlparse as _urlparse

well_known_router = APIRouter(tags=["oauth-discovery"])


def _well_known_path(base_url: str, suffix: str) -> str:
    """RFC 8615 placement: /.well-known/<suffix> goes BETWEEN host and path."""
    return f"/.well-known/{suffix}{_urlparse(base_url).path.rstrip('/')}"


def _well_known_url(base_url: str, suffix: str) -> str:
    u = _urlparse(base_url)
    return f"{u.scheme}://{u.netloc}{_well_known_path(base_url, suffix)}"


def _resource_metadata_url() -> str:
    explicit = os.getenv("MCP_RESOURCE_METADATA_URL", "").strip()
    if explicit:
        return explicit
    resource = _resource_uri()
    return _well_known_url(resource, "oauth-protected-resource") if resource else ""


def _protected_resource_metadata() -> dict[str, Any]:
    return {
        "resource": _resource_uri(),
        "authorization_servers": [_oauth_issuer()],
        "scopes_supported": list(PUBLIC_SCOPES),
        "bearer_methods_supported": ["header"],
        "resource_name": "CreditChek MCP Server",
    }


def _authorization_server_metadata() -> dict[str, Any]:
    resource = _resource_uri()
    return {
        "issuer": _oauth_issuer(),
        "token_endpoint": os.getenv("MCP_OAUTH_TOKEN_URL", "").strip() or f"{resource}/oauth/token",
        "jwks_uri": os.getenv("MCP_OAUTH_JWKS_URL", "").strip() or f"{resource}/oauth/jwks",
        "scopes_supported": list(PUBLIC_SCOPES),
        "grant_types_supported": ["client_credentials", GRANT_TOKEN_EXCHANGE],
        "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post"],
        "response_types_supported": [],        # no authorization endpoint yet
    }


def _serve_discovery(request: Request, base_url: str, suffix: str,
                     document: Callable[[], dict[str, Any]], *, strict: bool = True):
    """strict: the request path must be exactly the RFC place for this document
    (root routes). The /mcp/.well-known aliases skip that check."""
    if not (_oauth_issuer() and _resource_uri()):
        raise HTTPException(404, "Not found")
    if strict and request.url.path.rstrip("/") != _well_known_path(base_url, suffix):
        raise HTTPException(404, "Not found")
    return JSONResponse(document(), headers={"Cache-Control": "public, max-age=300"})


@well_known_router.get("/.well-known/oauth-protected-resource")
@well_known_router.get("/.well-known/oauth-protected-resource/{rest:path}")
async def oauth_protected_resource(request: Request):
    return _serve_discovery(request, _resource_uri(), "oauth-protected-resource",
                            _protected_resource_metadata)


@router.get("/.well-known/oauth-protected-resource")
async def oauth_protected_resource_alias(request: Request):
    return _serve_discovery(request, _resource_uri(), "oauth-protected-resource",
                            _protected_resource_metadata, strict=False)


@well_known_router.get("/.well-known/oauth-authorization-server")
@well_known_router.get("/.well-known/oauth-authorization-server/{rest:path}")
async def oauth_authorization_server(request: Request):
    return _serve_discovery(request, _oauth_issuer(), "oauth-authorization-server",
                            _authorization_server_metadata)


@router.get("/.well-known/oauth-authorization-server")
async def oauth_authorization_server_alias(request: Request):
    return _serve_discovery(request, _oauth_issuer(), "oauth-authorization-server",
                            _authorization_server_metadata, strict=False)


# ── OAUTH: TOKEN CHECKER (step 2) ────────────────────────────────────────────
#
# require_client is the ONE door for every HTTP route (POST /mcp, /call, /stream,
# /batch, /tools, /metrics). It returns a ClientContext and nothing downstream
# sees a raw token. Two kinds of bearer token are accepted:
#
#   * ES256 access tokens from the issuer above: signature, `iss`, `aud` (this
#     server's canonical URI), `exp`, `nbf`, `typ` and the claim shapes are all
#     checked, and CreditCliq tokens must be bound to a subscriber and a run.
#   * legacy HS256 business tokens, only while MCP_ALLOW_LEGACY_TOKENS is true. It is
#     OFF by default since the cutover; set it to true to roll back. Every legacy
#     request is counted per client (/mcp/metrics, "cutover") and each legacy client is
#     audited once per process (event "auth.legacy_token"), as is every refused one.
#
# LEGACY CODE TO DELETE once the cutover counters have stayed at zero: BusinessContext,
# issue_business_token, decode_business_token, context_from_legacy, _legacy_seen,
# _note_legacy_use, the HS256 branch of require_client, the hosted branch of _wildcard_ok,
# the MCP_LEGACY_PROTOCOL branch of mcp_rpc (initialize, ping), and their tests.
#
# The algorithm is never taken from the token: the ES256 path accepts only
# ES256 and the legacy path only HS256, so "alg: none" and key-confusion
# tricks are refused.
#
# Extra environment
# -----------------
# MCP_ALLOW_LEGACY_TOKENS      accept legacy HS256 business tokens   (default false)
# MCP_RESOURCE_METADATA_URL    protected-resource metadata URL advertised in every 401/403
#                              challenge. Default: the RFC 9728 well-known URL derived
#                              from MCP_RESOURCE_URI (served by the DISCOVERY section).


class OAuthTokenError(AuthError):
    """A token that must be answered 401 invalid_token."""


def _bearer_challenge(error: Optional[str] = None, description: Optional[str] = None,
                      scope: Optional[str] = None) -> dict[str, str]:
    """WWW-Authenticate value per RFC 6750 (+ resource_metadata, RFC 9728)."""
    parts = ['realm="creditchek-mcp"']
    meta = _resource_metadata_url()
    if meta:
        parts.append(f'resource_metadata="{meta}"')
    if error:
        parts.append(f'error="{error}"')
    if description:
        parts.append(f'error_description="{description.replace(chr(34), "")}"')
    if scope:
        parts.append(f'scope="{scope}"')
    return {"WWW-Authenticate": "Bearer " + ", ".join(parts)}


def _peek_header(token: str) -> dict[str, Any]:
    """The token's UNVERIFIED header, used only to route to the right checker."""
    try:
        header = json.loads(_b64url_decode(token.split(".")[0]))
        return header if isinstance(header, dict) else {}
    except Exception:
        return {}


def verify_access_token(token: str) -> ClientContext:
    """Verify an access token from the issuer above and build the ClientContext.
    Raises OAuthTokenError for anything wrong with it."""

    header = _peek_header(token)
    if header.get("alg") != OAUTH_SIGNING_ALG or str(header.get("typ", "")).lower() != OAUTH_TOKEN_TYPE_HEADER:
        raise OAuthTokenError("unsupported token")
    kid = header.get("kid")
    key = _keyring.public_key(kid) if isinstance(kid, str) else None
    if key is None:
        raise OAuthTokenError("unknown signing key")
    try:
        claims = jwt.decode(
            token, key, algorithms=[OAUTH_SIGNING_ALG],
            audience=_resource_uri(), issuer=_oauth_issuer(), leeway=10,
            options={"require": ["exp", "iat", "nbf", "iss", "aud", "sub", "jti"]},
        )
    except jwt.ExpiredSignatureError:
        raise OAuthTokenError("token expired")
    except jwt.InvalidAudienceError:
        raise OAuthTokenError("wrong audience")
    except jwt.PyJWTError:
        raise OAuthTokenError("invalid token")

    client_id, tenant_id = claims.get("client_id"), claims.get("tenant_id")
    if not (isinstance(client_id, str) and client_id and isinstance(tenant_id, str) and tenant_id
            and claims.get("sub") == client_id):
        raise OAuthTokenError("invalid token claims")
    try:
        client_type = ClientType(claims.get("client_type"))
    except ValueError:
        raise OAuthTokenError("invalid token claims")
    if client_type is ClientType.INTERNAL:
        raise OAuthTokenError("invalid token claims")
    environment = claims.get("environment")
    scope = claims.get("scope", "")
    if environment not in ("sandbox", "live") or not isinstance(scope, str):
        raise OAuthTokenError("invalid token claims")
    scopes = scope.split()
    problem = scopes_problem(client_type, scopes)
    if problem:
        raise OAuthTokenError(problem)

    subscriber, run = claims.get("subscriber_handle"), claims.get("run_id")
    for v in (subscriber, run):
        if v is not None and not (isinstance(v, str) and _OAUTH_ID_RE.match(v)):
            raise OAuthTokenError("invalid token claims")
    if client_type is ClientType.CREDITCLIQ_AGENT:
        if not (subscriber and run):
            raise OAuthTokenError("token is not bound to a subscriber and run")
    elif subscriber or run:
        raise OAuthTokenError("invalid token claims")

    tools = claims.get("tools")
    if tools is not None and not (isinstance(tools, list) and len(tools) <= 64
                                  and all(isinstance(t, str) and 0 < len(t) <= 64 for t in tools)):
        raise OAuthTokenError("invalid token claims")

    plan = claims.get("plan")
    if plan is not None and not (isinstance(plan, str) and _PLAN_RE.match(plan)):
        raise OAuthTokenError("invalid token claims")
    try:
        bureaus = _clean_bureaus(claims.get("bureaus"))
    except ValueError:
        raise OAuthTokenError("invalid token claims")
    if client_type is not ClientType.CREDITCLIQ_AGENT and (plan or bureaus is not None):
        raise OAuthTokenError("invalid token claims")

    return ClientContext(
        client_id=client_id, client_type=client_type, tenant_id=tenant_id,
        environment=environment, scopes=scopes, audience=_resource_uri(),
        subscriber_handle=subscriber, run_id=run, tools=tools, plan=plan, bureaus=bureaus,
        expires_at=datetime.fromtimestamp(claims["exp"], tz=timezone.utc),
    )


_legacy_seen: set[str] = set()


def _note_legacy_use(client: ClientContext) -> None:
    from .policy import _emit_audit  # back-edge: imported late to avoid a cycle
    if client.client_id not in _legacy_seen:
        _legacy_seen.add(client.client_id)
        logger.warning("Legacy business token in use by %s; move it to OAuth", client.client_id)
        _emit_audit({"event": "auth.legacy_token", "client_id": client.client_id,
                     "tenant_id": client.tenant_id})


async def require_client(request: Request, authorization: Optional[str] = Header(default=None)) -> ClientContext:
    _bind_trace_from_headers(request)
    oauth_ready = bool(_oauth_issuer() and _resource_uri() and _keyring.ready)
    legacy_secret = os.getenv("BUSINESS_TOKEN_SECRET")
    legacy_ready = bool(legacy_secret) and _env_bool("MCP_ALLOW_LEGACY_TOKENS", False)
    if not (oauth_ready or legacy_ready):
        raise HTTPException(503, "MCP authentication is not configured")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Bearer token required", headers=_bearer_challenge())
    token = authorization[7:].strip()
    alg = _peek_header(token).get("alg")
    try:
        if alg == OAUTH_SIGNING_ALG and oauth_ready:
            client = verify_access_token(token)
            metrics.count("auth", "oauth")
            return client
        if alg == "HS256" and legacy_ready:
            client = context_from_legacy(decode_business_token(token, legacy_secret or ""))
            metrics.count("auth", "legacy_token", client.client_id)
            _note_legacy_use(client)
            return client
        if alg == "HS256":
            metrics.count("auth", "legacy_rejected")
        raise OAuthTokenError("unsupported token")
    except AuthError as e:
        raise HTTPException(401, str(e), headers=_bearer_challenge("invalid_token", str(e)))




# ── TRACE CONTEXT ────────────────────────────────────────────────────────────
#
# Every tool call records a trace ID (architecture: "tool calls record trace ID"),
# so one agent run can be followed from the app, through this server, to the
# upstream API. W3C Trace Context is the format:
#
#   * IN: params._meta.traceparent / tracestate (the MCP convention), else the HTTP
#     traceparent / tracestate headers. _meta wins when both are present. A missing
#     or malformed value is not an error: the server starts a new trace.
#   * AUDIT: every audit event carries trace_id, span_id (this server's) and
#     parent_span_id (the caller's), so audit rows join to traces.
#   * OUT: the upstream CreditChek request carries traceparent with this server's
#     span, plus the caller's tracestate.
#   * SPANS: when the opentelemetry API is installed, execute_tool runs inside a
#     SERVER span "tools/call <tool>", a child of the caller's span, and the audit
#     and upstream ids switch to that span's. Without it (or with no SDK/exporter
#     configured, where the API is a no-op) the ids above are generated here.
#     Configure the exporter in your app's startup as usual; this file only creates
#     spans. Span attributes are tool, client, client type, tenant and outcome, never
#     arguments, results or subscriber details.

_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_TRACESTATE_OK = re.compile(r"^[\x20-\x7e]{1,512}$")


@dataclass(frozen=True)
class TraceContext:
    trace_id: str
    span_id: str                       # this server's span
    parent_span_id: Optional[str]      # the caller's span, when one was supplied
    flags: str = "01"
    tracestate: Optional[str] = None

    def traceparent(self) -> str:
        return f"00-{self.trace_id}-{self.span_id}-{self.flags}"


_TRACE: contextvars.ContextVar[Optional[TraceContext]] = contextvars.ContextVar("mcp_trace", default=None)


def parse_traceparent(value: Any) -> Optional[tuple[str, str, str]]:
    """(trace_id, parent_span_id, flags) from a valid version-00 traceparent, else None."""
    if not isinstance(value, str):
        return None
    m = _TRACEPARENT_RE.match(value.strip())
    if not m or set(m.group(1)) == {"0"} or set(m.group(2)) == {"0"}:
        return None
    return m.group(1), m.group(2), m.group(3)


def bind_trace(traceparent: Any = None, tracestate: Any = None) -> TraceContext:
    """Start this request's trace context: a child of the caller's when the traceparent is
    valid, otherwise a new root trace. Returns it and makes it current."""
    span_id = uuid.uuid4().hex[:16]
    parsed = parse_traceparent(traceparent)
    state = tracestate.strip() if isinstance(tracestate, str) and _TRACESTATE_OK.match(tracestate.strip()) else None
    if parsed:
        ctx = TraceContext(parsed[0], span_id, parsed[1], parsed[2], state)
    else:
        ctx = TraceContext(uuid.uuid4().hex, span_id, None, "01", None)
    _TRACE.set(ctx)
    return ctx


def _bind_trace_from_headers(request: Request) -> TraceContext:
    return bind_trace(request.headers.get("traceparent"), request.headers.get("tracestate"))


def _otel_tracer() -> Any:
    try:
        return ot_trace.get_tracer("creditchek.mcp")
    except Exception:
        return None


def _execute_tool_traced(inner: Callable[..., Any]) -> Callable[..., Any]:
    """Wraps execute_tool in a server span when OpenTelemetry is available."""
    import functools

    @functools.wraps(inner)
    async def execute_tool(*args: Any, **kwargs: Any) -> dict[str, Any]:
        from .tools import TOOL_INDEX  # back-edge: imported late to avoid a cycle
        tracer = _otel_tracer()
        if tracer is None:
            return await inner(*args, **kwargs)
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        name = args[0] if args else kwargs.get("tool_name")
        name = name if isinstance(name, str) and name in TOOL_INDEX else "unknown"
        client = kwargs.get("client")
        current = _TRACE.get()
        carrier: dict[str, str] = {}
        if current and current.parent_span_id:           # the caller's span is the parent
            carrier["traceparent"] = f"00-{current.trace_id}-{current.parent_span_id}-{current.flags}"
            if current.tracestate:
                carrier["tracestate"] = current.tracestate
        # An instrumented app (the web framework, a proxy) may already have a span open for
        # this request: join it. Otherwise the caller's span is the parent.
        active = ot_trace.get_current_span().get_span_context()
        parent_ctx = TraceContextTextMapPropagator().extract(carrier) if carrier and not active.is_valid else None
        attrs = {"creditchek.tool": name}
        if client is not None:
            attrs.update({"creditchek.client_id": client.client_id,
                          "creditchek.client_type": client.client_type.value,
                          "creditchek.tenant_id": client.tenant_id})
        with tracer.start_as_current_span(f"tools/call {name}", context=parent_ctx,
                                          kind=ot_trace.SpanKind.SERVER, attributes=attrs) as span:
            sc = span.get_span_context()
            token = None
            if sc.is_valid and span.is_recording():      # a real span (not the API's no-op stand-in)
                token = _TRACE.set(TraceContext(
                    format(sc.trace_id, "032x"), format(sc.span_id, "016x"),
                    current.parent_span_id if current else None,
                    f"{int(sc.trace_flags):02x}", current.tracestate if current else None))
            try:
                result = await inner(*args, **kwargs)
            finally:
                if token is not None:
                    _TRACE.reset(token)
            span.set_attribute("creditchek.outcome", "success" if result.get("success") else "error")
            if not result.get("success"):
                span.set_attribute("creditchek.error_code", str(result.get("error_code") or "unknown"))
                span.set_status(ot_trace.Status(ot_trace.StatusCode.ERROR))
            return result

    return execute_tool


# ── RUN GRANTS AND TOKEN EXCHANGE ────────────────────────────────────────────
#
# "CreditCliq agents: workload identity with token exchange, pre-registered, one
# subscriber, one run" (architecture). The runner must not be able to say which
# subscriber it acts for; something it does not control must vouch for the pair:
#
#   1. a trusted app BACKEND (client type app_backend, scope run:grant) decides that
#      run R of agent A may read subscriber S, and calls POST /mcp/oauth/run-grants;
#   2. it hands the signed run grant to the runner (a short-lived job parameter);
#   3. the runner authenticates as itself and exchanges the grant at /mcp/oauth/token
#      (RFC 8693, grant_type token-exchange). It gets an access token bound to S and
#      R, valid no longer than the grant;
#   4. the same grant may be exchanged again until it expires, which is how a long run
#      renews its access token. A grant is useless without the runner's own secret.
#
# The grant names the agent (client_id) and the tenant, so another client or tenant
# cannot use it. A run grant, a confirmation and an access token each have their own
# JWT type and none is accepted in place of another. The old way, where the runner
# sends subscriber_handle and run_id itself, is refused unless
# MCP_ALLOW_SELF_ASSERTED_SUBJECT=true (for local development only).
#
# Extra environment
# -----------------
# MCP_ALLOW_SELF_ASSERTED_SUBJECT   let a CreditCliq agent name its own subscriber with
#                                   client_credentials                     (default false)

GRANT_TOKEN_EXCHANGE = "urn:ietf:params:oauth:grant-type:token-exchange"
RUN_GRANT_TOKEN_TYPE = "urn:creditchek:params:oauth:token-type:run-grant"
ACCESS_TOKEN_TYPE_URI = "urn:ietf:params:oauth:token-type:access_token"
RUN_GRANT_JWT_TYPE = "run-grant+jwt"
RUN_GRANT_DEFAULT_TTL = 300
RUN_GRANT_MAX_TTL = 900


class RunGrantDenied(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def mint_run_grant(
    granted_by: ClientContext, agent: OAuthClient, subscriber_handle: str, run_id: str,
    ttl: Optional[int] = None, *, scopes: Optional[list[str]] = None,
    plan: Optional[str] = None, bureaus: Optional[list[str]] = None,
) -> tuple[str, int, str]:
    """Returns (jwt, expires_in_seconds, jti)."""
    now = int(time.time())
    ttl = max(30, min(ttl or RUN_GRANT_DEFAULT_TTL, RUN_GRANT_MAX_TTL))
    jti = uuid.uuid4().hex
    claims = {
        "iss": _oauth_issuer(), "aud": _resource_uri(), "iat": now, "nbf": now, "exp": now + ttl,
        "jti": jti, "sub": subscriber_handle, "run_id": run_id, "client_id": agent.client_id,
        "tenant_id": agent.tenant_id, "granted_by": granted_by.client_id,
    }
    if scopes is not None:
        claims["scope"] = " ".join(scopes)     # what the subscriber's plan lets THIS agent use
    if plan:
        claims["plan"] = plan
    if bureaus is not None:
        claims["bureaus"] = list(bureaus)
    return _keyring.sign(claims, typ=RUN_GRANT_JWT_TYPE), ttl, jti


def _grant_entitlements(claims: dict[str, Any]) -> dict[str, Any]:
    """The plan, scopes and bureaus a verified run grant carries, checked for shape.
    A grant with no plan or scopes is refused unless MCP_REQUIRE_GRANT_SCOPES=false (rollout only),
    because exchanging it would give the agent its full scopes whatever the subscriber's plan."""
    scope, plan = claims.get("scope"), claims.get("plan")
    scopes: Optional[list[str]] = None
    if scope is not None:
        if not isinstance(scope, str):
            raise RunGrantDenied("invalid")
        scopes = scope.split()
        if not scopes or scopes_problem(ClientType.CREDITCLIQ_AGENT, scopes):
            raise RunGrantDenied("invalid")
    if plan is not None and not (isinstance(plan, str) and _PLAN_RE.match(plan)):
        raise RunGrantDenied("invalid")
    try:
        bureaus = _clean_bureaus(claims.get("bureaus"))
    except ValueError:
        raise RunGrantDenied("invalid")
    if _env_bool("MCP_REQUIRE_GRANT_SCOPES", True) and (scopes is None or plan is None):
        raise RunGrantDenied("no_entitlements")
    return {"scopes": scopes, "plan": plan, "bureaus": bureaus}


def verify_run_grant(token: str, client: OAuthClient) -> dict[str, Any]:
    """The claims of a valid run grant issued for exactly this authenticated client."""

    header = _peek_header(token)
    kid = header.get("kid")
    key = _keyring.public_key(kid) if isinstance(kid, str) else None
    if (header.get("alg") != OAUTH_SIGNING_ALG or str(header.get("typ", "")).lower() != RUN_GRANT_JWT_TYPE
            or key is None):
        raise RunGrantDenied("invalid")
    try:
        claims = jwt.decode(
            token, key, algorithms=[OAUTH_SIGNING_ALG], audience=_resource_uri(), issuer=_oauth_issuer(),
            leeway=5, options={"require": ["exp", "iat", "nbf", "iss", "aud", "sub", "jti"]})
    except jwt.ExpiredSignatureError:
        raise RunGrantDenied("expired")
    except jwt.PyJWTError:
        raise RunGrantDenied("invalid")
    if claims.get("client_id") != client.client_id or claims.get("tenant_id") != client.tenant_id:
        raise RunGrantDenied("wrong_client")
    for field in ("sub", "run_id", "granted_by"):
        value = claims.get(field)
        if not (isinstance(value, str) and _OAUTH_ID_RE.match(value)):
            raise RunGrantDenied("invalid")
    claims["entitlements"] = _grant_entitlements(claims)
    return claims


class RunGrantRequest(BaseModel):
    client_id: str                 # the CreditCliq agent that may use the grant
    subscriber_handle: str
    run_id: str
    ttl_seconds: Optional[int] = None
    # The subscriber's plan, as decided by the Entitlements service. The backend sends the plan name
    # and the scopes (and bureaus) it allows; the server narrows them to what this agent may hold.
    plan: Optional[str] = None
    scopes: Optional[list[str]] = None
    bureaus: Optional[list[str]] = None


def _plan_ceilings() -> Optional[dict[str, list[str]]]:
    """MCP_PLAN_CEILINGS_JSON: {"entry": ["credit:facts", ...], ...}, the most each plan may ever
    get. Optional defence in depth against a backend bug. Raises ValueError when it is malformed."""
    raw = os.getenv("MCP_PLAN_CEILINGS_JSON", "").strip()
    if not raw:
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("not an object")
    out: dict[str, list[str]] = {}
    for name, scopes in data.items():
        if not (isinstance(name, str) and _PLAN_RE.match(name) and isinstance(scopes, list)
                and scopes and scopes_problem(ClientType.CREDITCLIQ_AGENT, scopes) is None):
            raise ValueError("bad plan entry")
        out[name] = list(dict.fromkeys(scopes))
    return out


def _resolve_entitlements(req: RunGrantRequest, agent: OAuthClient
                          ) -> tuple[Optional[list[str]], Optional[str], Optional[list[str]]]:
    """(scopes, plan, bureaus) to sign into the grant. Raises HTTPException."""
    try:
        ceilings = _plan_ceilings()
    except ValueError:
        logger.error("MCP_PLAN_CEILINGS_JSON is invalid; refusing run grants")
        raise HTTPException(503, "Plan ceilings are misconfigured")
    require = _env_bool("MCP_REQUIRE_GRANT_SCOPES", True)
    plan = req.plan
    if plan is not None and not _PLAN_RE.match(plan):
        raise HTTPException(400, "plan must be 1-32 characters: lower-case letters, digits, _ and -")
    if plan is None and (require or ceilings is not None):
        raise HTTPException(400, "plan is required")
    if ceilings is not None and plan not in ceilings:
        raise HTTPException(400, "unknown plan")
    requested: Optional[list[str]] = None
    if req.scopes is not None:
        requested = list(dict.fromkeys(req.scopes))
        if not requested or scopes_problem(ClientType.CREDITCLIQ_AGENT, requested):
            raise HTTPException(400, "scopes must be a non-empty list of public scopes")
    elif ceilings is not None:
        requested = list(ceilings[plan])           # the server knows the plan: the backend may send only its name
    elif require:
        raise HTTPException(400, "scopes are required")
    if requested is not None:
        if ceilings is not None:
            requested = [s for s in requested if s in ceilings[plan]]
        requested = [s for s in requested if s in agent.allowed_scopes]
        if not requested:
            raise HTTPException(400, "this plan includes none of this agent's scopes")
    try:
        bureaus = _clean_bureaus(req.bureaus)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return requested, plan, bureaus


@router.post("/oauth/run-grants")
async def issue_run_grant(req: RunGrantRequest, client: ClientContext = Depends(require_client)):
    """Called by an app BACKEND that has decided one agent run may read one subscriber."""
    if client.client_type is not ClientType.APP_BACKEND or "run:grant" not in client.scopes:
        raise HTTPException(403, "Only an app backend may grant a run", headers=_bearer_challenge(
            "insufficient_scope", "run:grant is required", "run:grant"))
    if not (_oauth_issuer() and _resource_uri() and _keyring.ready):
        raise HTTPException(503, "Run grants are not configured")
    await enforce_rate_limit(client)
    for value in (req.client_id, req.subscriber_handle, req.run_id):
        if not _OAUTH_ID_RE.match(value):
            raise HTTPException(400, "client_id, subscriber_handle and run_id must be 1-128 characters: "
                                     "letters, digits and . _ : -")
    agent = _client_registry.get(req.client_id)
    # One message for every reason, so this endpoint cannot be used to probe other tenants.
    if (agent is None or agent.disabled or agent.client_type is not ClientType.CREDITCLIQ_AGENT
            or agent.tenant_id != client.tenant_id):
        raise HTTPException(400, "client_id is not a CreditCliq agent in your tenant")
    scopes, plan, bureaus = _resolve_entitlements(req, agent)
    token, ttl, jti = mint_run_grant(client, agent, req.subscriber_handle, req.run_id, req.ttl_seconds,
                                     scopes=scopes, plan=plan, bureaus=bureaus)
    _token_audit("run_grant.issued", granted_by=client.client_id, tenant_id=client.tenant_id,
                 agent_client_id=agent.client_id, subscriber_handle=req.subscriber_handle,
                 run_id=req.run_id, jti=jti, expires_in=ttl, plan=plan, scopes=scopes, bureaus=bureaus)
    body: dict[str, Any] = {"run_grant": token, "token_type": RUN_GRANT_TOKEN_TYPE, "expires_in": ttl}
    if scopes is not None:
        body["scope"] = " ".join(scopes)           # what the agent will be able to get, after narrowing
    return JSONResponse(body, headers=_NO_STORE)




# ── METRICS ──────────────────────────────────────────────────────────────────


class _Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.calls: dict[str, int] = defaultdict(int)
        self.errors: dict[str, int] = defaultdict(int)
        self.total_ms: dict[str, float] = defaultdict(float)
        self.cache_hits = 0
        self.cache_misses = 0
        self.retries = 0
        # Cutover visibility: who still depends on the legacy paths.
        self.auth: dict[str, int] = defaultdict(int)             # oauth, legacy_token, legacy_rejected
        self.protocol: dict[str, int] = defaultdict(int)         # modern, legacy, refused
        self.legacy_clients: dict[str, int] = defaultdict(int)   # client id -> legacy-token requests

    def count(self, group: str, key: str, client_id: Optional[str] = None) -> None:
        with self._lock:
            getattr(self, group)[key] += 1
            if client_id:
                self.legacy_clients[client_id[:100]] += 1

    def record(self, tool: str, ok: bool, ms: float) -> None:
        with self._lock:
            self.calls[tool] += 1
            self.total_ms[tool] += ms
            if not ok:
                self.errors[tool] += 1

    def bump(self, field: str) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + 1)

    def snapshot(self) -> dict[str, Any]:
        from .tools import breaker_snapshot  # back-edge: imported late to avoid a cycle
        with self._lock:
            return {
                "tools": {
                    t: {
                        "calls": n,
                        "errors": self.errors.get(t, 0),
                        "avg_ms": round(self.total_ms[t] / n, 1) if n else 0,
                    }
                    for t, n in self.calls.items()
                },
                "cache": {"hits": self.cache_hits, "misses": self.cache_misses},
                "upstream_retries": self.retries,
                # Delete the legacy code when legacy_token and legacy (protocol) have stayed at
                # zero for as long as you are willing to wait, and legacy_token_clients is empty.
                "breakers": breaker_snapshot(),
                "cutover": {
                    "auth": dict(self.auth),
                    "protocol": dict(self.protocol),
                    "legacy_token_clients": dict(self.legacy_clients),
                },
            }


metrics = _Metrics()




def _expected_audience() -> str:
    return _resource_uri() or os.getenv("MCP_AUDIENCE", "creditchek-mcp")