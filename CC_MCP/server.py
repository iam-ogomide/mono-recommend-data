"""Execution, REST routes, /mcp JSON-RPC endpoint and protocol (2026-07-28 plus optional legacy).

Part of the CreditChek MCP server package (split from the original single-file mcp.py).
See __init__.py for the environment variables.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional
from fastapi import Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from urllib.parse import urlparse as _urlparse

logger = logging.getLogger(__name__)

from .policy import (_current_audit_sink)

from .auth import router

from .auth import (
    ClientContext,
    ClientType,
    TOOL_SCOPE,
    _TRACE,
    _bearer_challenge,
    _enforce_rate_limit,
    enforce_rate_limit,
    _env_bool,
    _env_int,
    _execute_tool_traced,
    _keyring,
    _resource_uri,
    bind_trace,
    internal_context,
    metrics,
    require_client,
)
from .agent_tools import AGENT_TOOL_NAMES, TOOL_ALIASES, default_idempotency_key, handle_agent_tool
from .tools import (
    TOOLS,
    TOOL_INDEX,
    _CACHE_SCOPE,
    _RETRIES,
    _validate_args,
    handle_credit_tool,
    handle_income_tool,
    handle_kyc_tool,
    handle_recovapro_tool,
)
from .policy import (
    CONFIRM_META_KEY,
    ConfirmationDenied,
    ConsentDenied,
    Decision,
    PaidDenied,
    _PaidCall,
    _audit_event,
    _args_mac,
    _audit_http_denial,
    _catalogue_allows,
    _charged_units,
    _consent_scope,
    _consume_confirmation,
    _emit_audit,
    _paid_units,
    _settle_confirmation,
    authorize,
    begin_paid_call,
    complete_idempotency,
    refresh_stops,
    confirmation_required,
    require_consent,
    settle_paid_call,
    tool_visible,
    verify_confirmation,
)
from .redaction import (
    RedactionBlocked,
    _apply_redaction,
    _public_error,
)

# ── PYDANTIC MODELS FOR HTTP API ─────────────────────────────────────────────


class ToolCallRequest(BaseModel):
    tool_name: str = Field(..., description="Name of the tool to call")
    arguments: dict[str, Any] = Field(default_factory=dict, description="Tool arguments")


class ToolCallResponse(BaseModel):
    success: bool
    tool_name: str
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    error_code: Optional[str] = None
    retryable: Optional[bool] = None
    execution_time_ms: Optional[float] = None
    business_id: Optional[str] = None
    request_id: Optional[str] = None
    replayed: Optional[bool] = None


class ServerInfo(BaseModel):
    name: str = "credit-intelligence-mcp-server"
    version: str = "3.0.0"
    protocol_version: str = "2026-07-28"
    capabilities: dict[str, Any] = Field(
        # The tool list is static for the life of the process, so listChanged is False.
        default_factory=lambda: {"tools": {"listChanged": False}, "streaming": True}
    )




def _enforce_tool_access(client: ClientContext, tool_names: list[str]) -> None:
    """Early HTTP-level rejection (real 403/404). authorize() inside execute_tool
    repeats these checks and adds the rest, so a direct caller cannot skip them."""
    unknown = [t for t in tool_names if t not in TOOL_INDEX]
    if unknown:
        _audit_http_denial(client, unknown, "unknown_tool")
        raise HTTPException(404, f"Unknown tool: {unknown[0]}")
    denied = [t for t in tool_names if not tool_visible(client, t)]
    if denied:
        _audit_http_denial(client, denied, "scope_denied")
        # Name the scope to ask for, but only when asking would help: a tool outside
        # the client's catalogue stays closed whatever scope it holds.
        needed = TOOL_SCOPE.get(denied[0]) if _catalogue_allows(client, denied[0]) else None
        raise HTTPException(
            403, f"Token not permitted to call: {denied[0]}",
            headers=_bearer_challenge("insufficient_scope", "token not permitted to call this tool", needed))




# ── EXECUTION ────────────────────────────────────────────────────────────────


def _normalize(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Opt-in: give KYC results the same unwrapped shape credit tools use."""
    if (
        tool_name.startswith("kyc_")
        and isinstance(result, dict)
        and result.get("status") is True
        and isinstance(result.get("data"), dict)
    ):
        data = dict(result["data"])
        if "identity_match" in result:
            data["identity_match"] = result["identity_match"]
        return data
    return result


async def _execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    normalize: bool = False,
    upstream_retries: Optional[int] = None,
    business_id: Optional[str] = None,
    client: Optional[ClientContext] = None,
    idempotency_key: Optional[str] = None,
    confirmation: Optional[str] = None,
) -> dict[str, Any]:
    """Run a tool. Returns {success, tool_name, result, error, error_code,
    retryable, execution_time_ms}.

    normalize=True unwraps KYC responses to their `data` object (the shape the
    credit tools already return). Default False keeps today's shapes so existing
    callers keep working.

    upstream_retries overrides the transport-level retry count for this call
    (None = server default). Callers that run their own retry loop pass 0.
    business_id is the business the call is made for. HTTP callers pass their
    token's business, and it scopes the lookup cache (see _CACHE_SCOPE).
    client is who is calling (see ClientContext). Its redaction profile decides
    what the result may contain (see REDACTION). Omitted for in-process callers,
    who are treated as INTERNAL and get results unredacted.
    idempotency_key makes a retry of a PAID call return the first result instead of
    paying twice (see PAID CALLS); ignored for free tools and for INTERNAL callers.
    confirmation is the signed token proving a person approved this exact call, required
    for paid tools when the client type needs it (see CONFIRMATION TOKENS).
    """
    start = time.perf_counter()
    request_id = uuid.uuid4().hex
    audit_state: dict[str, Any] = {"decision": None, "redaction": None, "consent_id": None,
                                   "units": 0, "replayed": False, "ledger_write_failed": False,
                                   "confirmed_by": None, "confirmation_id": None}
    client = client or internal_context(business_id)
    if business_id is None and client.client_type is not ClientType.INTERNAL:
        business_id = client.tenant_id

    def finish(
        ok: bool,
        result: Any = None,
        error: Optional[str] = None,
        code: Optional[str] = None,
        retryable: bool = False,
    ) -> dict[str, Any]:
        ms = (time.perf_counter() - start) * 1000
        metrics.record(tool_name, ok, ms)
        _emit_audit(_audit_event(
            request_id=request_id, tool=tool_name, client=client, arguments=arguments,
            decision=audit_state["decision"], ok=ok, code=code, retryable=retryable,
            ms=ms, redaction=audit_state["redaction"], consent_id=audit_state["consent_id"],
            extra={"units": audit_state["units"], "replayed": audit_state["replayed"],
                   "confirmed_by": audit_state["confirmed_by"], "confirmation_id": audit_state["confirmation_id"],
                   "ledger_write_failed": audit_state["ledger_write_failed"]}))
        return {
            "request_id": request_id,
            "success": ok,
            "tool_name": tool_name,
            "result": result,
            "error": error,
            "error_code": code,
            "retryable": retryable,
            "execution_time_ms": ms,
        }

    if tool_name not in TOOL_INDEX:
        return finish(False, error=f"Unknown tool: {tool_name}", code="unknown_tool")

    arguments = arguments or {}
    await refresh_stops()          # shared stop switches, at most once a second per worker
    decision = authorize(client, tool_name, arguments)
    audit_state["decision"] = decision
    if not decision.allow:
        return finish(False, error=decision.reason, code=decision.code)

    if _env_bool("MCP_VALIDATE_ARGS", True):
        problems = _validate_args(tool_name, arguments)
        if problems:
            return finish(
                False, error="Invalid arguments: " + "; ".join(problems), code="invalid_input"
            )

    scope = _consent_scope(tool_name)
    if client.subscriber_handle and scope:
        try:
            audit_state["consent_id"] = await require_consent(client.subscriber_handle, scope)
        except ConsentDenied as e:
            audit_state["decision"] = Decision(allow=False, code=e.code, reason=e.message,
                                               checks=decision.checks)
            return finish(False, error=e.message, code=e.code, retryable=e.retryable)
        decision.checks.append("consent")

    confirm_claims: Optional[dict[str, Any]] = None
    if confirmation_required(client, tool_name, arguments):
        try:
            confirm_claims = verify_confirmation(client, tool_name, arguments, confirmation)
        except ConfirmationDenied as e:
            audit_state["decision"] = Decision(allow=False, code=e.code, reason=e.message,
                                               checks=decision.checks)
            return finish(False, error=e.message, code=e.code)
        audit_state["confirmed_by"] = confirm_claims.get("confirmed_by")
        audit_state["confirmation_id"] = confirm_claims["jti"]
        decision.checks.append("confirmed")

    units = _paid_units(tool_name, arguments)
    paid: Optional[_PaidCall] = None
    if units:
        # The scheduled pull has a server-derived key (subscriber, bureau, month) that
        # replaces whatever the caller sent, so one cycle can never be charged twice.
        idempotency_key = default_idempotency_key(
            client, tool_name, arguments, confirm_claims["jti"] if confirm_claims else None) or idempotency_key
        try:
            paid = await begin_paid_call(client, tool_name, arguments, units, idempotency_key)
        except PaidDenied as e:
            audit_state["decision"] = Decision(allow=False, code=e.code, reason=e.message,
                                               checks=decision.checks)
            return finish(False, error=e.message, code=e.code, retryable=e.retryable)
        if paid.replay is not None:
            audit_state["replayed"] = True
            stored = paid.replay
            resp = finish(bool(stored.get("success")), result=stored.get("result"),
                          error=stored.get("error"), code=stored.get("error_code"),
                          retryable=bool(stored.get("retryable")))
            resp["replayed"] = True
            return resp
        decision.checks.append("quota")

    if confirm_claims is not None:     # a replay above returned already: it spends nothing new
        try:
            fresh = await _consume_confirmation(confirm_claims["jti"], confirm_claims["args_mac"])
            unavailable = False
        except Exception as e:
            logger.error("Confirmation store unavailable: %s", type(e).__name__)
            fresh, unavailable = False, True
        if not fresh:
            if paid is not None:
                await settle_paid_call(paid, client, tool_name, request_id, 0, False,
                                       audit_state["consent_id"], audit_state)
                await complete_idempotency(paid, {}, keep=False)
            code = "confirmation_unavailable" if unavailable else "confirmation_used"
            msg = ("Confirmations could not be checked, so the call was refused" if unavailable
                   else "This confirmation was already used; ask the person again")
            audit_state["decision"] = Decision(allow=False, code=code, reason=msg, checks=decision.checks)
            return finish(False, error=msg, code=code, retryable=unavailable)
        decision.checks.append("confirmation_spent")

    token = _RETRIES.set(upstream_retries) if upstream_retries is not None else None
    scope_token = _CACHE_SCOPE.set(str(business_id)) if business_id else None
    try:
        # An alias runs its target's handler; everything above (authorize, consent, audit) used the
        # name the caller asked for.
        dispatch = TOOL_ALIASES.get(tool_name, tool_name)
        if tool_name in AGENT_TOOL_NAMES:      # by name: a dotted name must never reach a prefix handler
            out = await handle_agent_tool(tool_name, arguments, client)
        elif dispatch.startswith("kyc_"):
            out = await handle_kyc_tool(dispatch, arguments)
        elif dispatch.startswith("credit_"):
            out = await handle_credit_tool(dispatch, arguments)
        elif dispatch.startswith("income_"):
            out = await handle_income_tool(dispatch, arguments, client)
        else:
            out = await handle_recovapro_tool(dispatch, arguments)
    except Exception as e:
        logger.exception("Error executing tool %s", tool_name)
        if confirm_claims is not None:
            await _settle_confirmation(confirm_claims["jti"], confirm_claims["args_mac"], kept=False)
        if paid is not None:     # failed before any provider answer: give the units back
            await settle_paid_call(paid, client, tool_name, request_id, 0, False,
                                   audit_state["consent_id"], audit_state)
            await complete_idempotency(paid, {}, keep=False)
        return finish(False, error=_public_error(str(e), "internal", client), code="internal")
    finally:
        if token is not None:
            _RETRIES.reset(token)
        if scope_token is not None:
            _CACHE_SCOPE.reset(scope_token)

    charged = 0
    if paid is not None:     # settle the money first so the audit event can carry it
        charged = _charged_units(tool_name, out, units)
        audit_state["units"] = charged
        await settle_paid_call(paid, client, tool_name, request_id, charged,
                               not out.get("error"), audit_state["consent_id"], audit_state)

    if confirm_claims is not None:
        kept = charged > 0 if paid is not None else not out.get("error")
        await _settle_confirmation(confirm_claims["jti"], confirm_claims["args_mac"], kept=kept)

    if out.get("error"):
        code = out.get("code") or "upstream_error"
        resp = finish(
            False,
            error=_public_error(out.get("message") or "Unknown error from API", code, client),
            code=code,
            retryable=bool(out.get("retryable", False)),
        )
        await complete_idempotency(paid, resp, keep=charged > 0)
        return resp
    result = _normalize(tool_name, out) if normalize else out
    try:
        result = _apply_redaction(tool_name, result, client, audit_state)
    except RedactionBlocked as e:
        resp = finish(False, error=_public_error(str(e), e.code, client), code=e.code)
        await complete_idempotency(paid, resp, keep=charged > 0)
        return resp
    resp = finish(True, result=result)
    await complete_idempotency(paid, resp, keep=charged > 0)
    return resp


execute_tool = _execute_tool_traced(_execute_tool)


# ── HTTP / SSE ENDPOINTS ─────────────────────────────────────────────────────


def _to_response(
    tool_name: str, result: dict[str, Any], client: ClientContext
) -> ToolCallResponse:
    return ToolCallResponse(
        success=result.get("success", False),
        tool_name=tool_name,
        result=result.get("result"),
        error=result.get("error"),
        error_code=result.get("error_code"),
        retryable=result.get("retryable"),
        execution_time_ms=result.get("execution_time_ms"),
        business_id=client.tenant_id,
        request_id=result.get("request_id"),
        replayed=result.get("replayed"),
    )


@router.get("/info")
async def get_server_info():
    return ServerInfo().model_dump()


@router.get("/tools")
async def list_tools(client: ClientContext = Depends(require_client)):
    visible = [t for t in TOOLS if tool_visible(client, t["name"])]
    return {"tools": visible, "total": len(visible)}


@router.post("/call", response_model=ToolCallResponse)
async def call_tool(
    req: ToolCallRequest,
    client: ClientContext = Depends(require_client),
    idempotency_key: Optional[str] = Header(default=None),
    x_confirmation_token: Optional[str] = Header(default=None),
):
    _enforce_tool_access(client, [req.tool_name])
    await enforce_rate_limit(client, tools=[req.tool_name])
    logger.info("Tool call %s by client %s", req.tool_name, client.client_id)
    result = await execute_tool(req.tool_name, req.arguments, business_id=client.tenant_id,
                                client=client, idempotency_key=idempotency_key,
                                confirmation=x_confirmation_token)
    return _to_response(req.tool_name, result, client)


@router.post("/stream")
async def stream_tool_call(
    request: ToolCallRequest, client: ClientContext = Depends(require_client),
    idempotency_key: Optional[str] = Header(default=None),
    x_confirmation_token: Optional[str] = Header(default=None),
):
    # Checked before the stream opens so denials are real HTTP errors.
    _enforce_tool_access(client, [request.tool_name])
    await enforce_rate_limit(client, tools=[request.tool_name])

    def sse(event: str, payload: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"

    async def event_generator():
        try:
            yield sse("start", {"tool": request.tool_name, "timestamp": datetime.now(timezone.utc).isoformat()})
            result = await execute_tool(
                request.tool_name, request.arguments,
                business_id=client.tenant_id, client=client,
                idempotency_key=idempotency_key, confirmation=x_confirmation_token,
            )
            yield sse("result", result)
            yield sse("complete", {"tool": request.tool_name, "timestamp": datetime.now(timezone.utc).isoformat()})
        except Exception as e:
            yield sse("error", {"error": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/batch")
async def batch_call_tools(
    requests: list[ToolCallRequest], client: ClientContext = Depends(require_client),
    idempotency_key: Optional[str] = Header(default=None),
):
    max_batch = _env_int("MCP_MAX_BATCH", 10)
    if len(requests) > max_batch:
        raise HTTPException(413, f"Batch too large: max {max_batch} calls")
    # All-or-nothing: refuse the whole batch before spending anything.
    _enforce_tool_access(client, [r.tool_name for r in requests])
    await enforce_rate_limit(client, cost=max(len(requests), 1), tools=[r.tool_name for r in requests])

    results = await asyncio.gather(
        *(execute_tool(r.tool_name, r.arguments, business_id=client.tenant_id,
                       client=client,
                       idempotency_key=f"{idempotency_key}:{i}" if idempotency_key else None)
          for i, r in enumerate(requests))
    )  # order preserved; upstream concurrency is bounded by the semaphore
    return {
        "results": results,
        "total": len(results),
        "successful": sum(1 for r in results if r.get("success")),
        "business_id": client.tenant_id,
    }


@router.get("/metrics")
async def get_metrics(client: ClientContext = Depends(require_client)):
    if client.client_type is not ClientType.STAFF and "mcp:admin" not in client.scopes:
        raise HTTPException(403, "Admin token required", headers=_bearer_challenge(
            "insufficient_scope", "admin access required", "mcp:admin"))
    snapshot = metrics.snapshot()
    stats = getattr(_current_audit_sink(), "stats", None)
    if callable(stats):
        snapshot["audit"] = stats()         # queued, written, spilled, dropped, queue_depth, healthy
    return snapshot

# ── MCP PROTOCOL ENDPOINT (JSON-RPC 2.0 over Streamable HTTP, no sessions) ───
#
# POST /mcp is what a standard MCP client connects to (Claude, the Anthropic API
# `mcp_servers` connector, LangChain MCP adapters, IDEs). It reuses the same auth,
# allow-list, rate limit and execute_tool as the REST routes above, which stay for
# existing callers. Replies are plain application/json (the spec allows this); we
# do not open an SSE stream, so GET /mcp answers 405.

MCP_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")   # legacy, initialize-based

# ── PROTOCOL 2026-07-28 (stateless) ALONGSIDE THE LEGACY HANDSHAKE ───────────
#
# This server is MODERN-ONLY by default. A request is modern when its params._meta
# carries io.modelcontextprotocol/protocolVersion. Anything else is refused with
# 400 UnsupportedProtocolVersion, which tells a client this is a modern server,
# unless MCP_LEGACY_PROTOCOL=true switches the old initialize-based path back on
# (initialize, ping, responses without the new fields), for clients that cannot
# speak 2026-07-28 yet. Modern
# requests are validated against the transport rules: MCP-Protocol-Version must
# match the _meta version, Mcp-Method must match the method, and tools/call needs
# Mcp-Name matching params.name; failures are 400 HeaderMismatch (-32020). An
# unknown version is 400 UnsupportedProtocolVersion (-32022) listing what we
# support. Modern requests get server/discover, tools/list and tools/call;
# initialize and ping no longer exist for them (404, -32601). Every modern
# result carries resultType and _meta serverInfo; tools/list adds ttlMs and
# cacheScope ("private": the list depends on the caller's scopes).
# Authentication runs first, so an unauthenticated caller learns nothing here.
#
# Multi round-trip requests are implemented for ONE purpose: asking a person to confirm a
# paid or T3 call (see INPUT REQUIRED below). Verified against the official MCP Python SDK
# (mcp 2.3.0) over real HTTP, approve and decline.
#
# Not implemented, on purpose (Next in the architecture): subscriptions/listen,
# the tasks extension, x-mcp-header.
#
# Extra environment
# -----------------
# MCP_LEGACY_PROTOCOL      accept the pre-2026 initialize handshake too   (default false)
# MCP_ALLOWED_ORIGINS      comma-separated browser origins allowed to call POST /mcp, in
#                          addition to this server's own origin (the Origin header is
#                          validated only when present, as the spec requires)
# MCP_TOOLS_LIST_TTL_MS    freshness hint on tools/list      (default 60000)

MCP_MODERN_VERSIONS = ("2026-07-28",)


def _legacy_enabled() -> bool:
    return _env_bool("MCP_LEGACY_PROTOCOL", False)


def _supported_versions() -> list[str]:
    return list(MCP_MODERN_VERSIONS) + (list(MCP_PROTOCOL_VERSIONS) if _legacy_enabled() else [])


_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
ERR_HEADER_MISMATCH = -32020
ERR_UNSUPPORTED_VERSION = -32022
DISCOVER_TTL_MS = 300_000

_MCP_INSTRUCTIONS = (
    "CreditChek identity, credit-bureau and e-mandate tools for Nigerian lending. "
    "Bureau and KYC lookups are billed per call. Prefer recovapro_check_mandate_status "
    "over recovapro_verify_mandate unless borrower details are needed (it returns no PII). "
    "Pass first_name, last_name and dob to kyc_verify_bvn / kyc_verify_nin to get an "
    "identity_match block."
)


def _rpc_ok(id_: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _rpc_error(id_: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def _allowed_origins() -> set[str]:
    out = {o.strip().rstrip("/").lower() for o in os.getenv("MCP_ALLOWED_ORIGINS", "").split(",") if o.strip()}
    resource = _resource_uri()
    if resource:
        u = _urlparse(resource)
        out.add(f"{u.scheme}://{u.netloc}".lower())
    return out


async def _check_origin(request: Request) -> None:
    """DNS-rebinding defence (transport spec): an Origin header, when present, must be
    one we allow. Runs before authentication. Non-browser clients send none."""
    origin = request.headers.get("origin")
    if origin is not None and origin.strip().rstrip("/").lower() not in _allowed_origins():
        raise HTTPException(403, "Origin not allowed")


def _decode_header_value(value: str) -> Optional[str]:
    """Mcp-Name may be sent as =?base64?...?= when it is not plain ASCII."""
    if value.startswith("=?base64?") and value.endswith("?="):
        try:
            return base64.b64decode(value[9:-2], validate=True).decode("utf-8")
        except Exception:
            return None
    return value


def _modern_error(id_: Any, status: int, code: int, message: str, data: Any = None) -> JSONResponse:
    err = _rpc_error(id_, code, message)
    if data is not None:
        err["error"]["data"] = data
    return JSONResponse(err, status_code=status)


def _modern_preflight(request: Request, id_: Any, method: str, params: dict[str, Any]
                      ) -> tuple[bool, Optional[JSONResponse]]:
    """Returns (is_modern, error_response). Legacy requests come back (False, None)."""
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    meta_version = meta.get(_META_VERSION)
    header_version = request.headers.get("mcp-protocol-version")

    if meta_version is None:
        if header_version in MCP_MODERN_VERSIONS:        # claims modern but the body does not
            return True, _modern_error(id_, 400, ERR_HEADER_MISMATCH,
                                       f"Header mismatch: _meta.{_META_VERSION} is missing")
        if _legacy_enabled():
            return False, None                            # legacy era, untouched
        metrics.count("protocol", "refused")
        return True, _modern_error(id_, 400, ERR_UNSUPPORTED_VERSION, "Unsupported protocol version",
                                   {"supported": _supported_versions(), "requested": header_version})

    if not isinstance(meta_version, str) or meta_version not in MCP_MODERN_VERSIONS:
        return True, _modern_error(id_, 400, ERR_UNSUPPORTED_VERSION, "Unsupported protocol version",
                                   {"supported": _supported_versions(), "requested": meta_version})
    if header_version != meta_version:
        return True, _modern_error(id_, 400, ERR_HEADER_MISMATCH,
                                   "Header mismatch: MCP-Protocol-Version is missing or differs from _meta")
    if request.headers.get("mcp-method") != method:
        return True, _modern_error(id_, 400, ERR_HEADER_MISMATCH,
                                   "Header mismatch: Mcp-Method is missing or differs from the method")
    if method == "tools/call":
        raw = request.headers.get("mcp-name")
        name = _decode_header_value(raw) if raw is not None else None
        if name is None or name != params.get("name"):
            return True, _modern_error(id_, 400, ERR_HEADER_MISMATCH,
                                       "Header mismatch: Mcp-Name is missing or differs from params.name")
    return True, None


def _modern_result(result: dict[str, Any]) -> dict[str, Any]:
    """resultType and serverInfo on every modern result."""
    info = ServerInfo()
    meta = dict(result["_meta"]) if isinstance(result.get("_meta"), dict) else {}
    meta[_META_SERVER_INFO] = {"name": info.name, "version": info.version}
    return {**result, "resultType": result.get("resultType", "complete"), "_meta": meta}


# ── INPUT REQUIRED (multi round-trip, 2026-07-28) ────────────────────────────
#
# A call that needs a person's confirmation does not fail with an opaque error when
# the client can ask for it. The server answers tools/call with an InputRequiredResult:
# an elicitation form asking for the confirmation token, and a requestState. The
# client (the Orchestrator) shows the exact terms in the app, the app backend mints the
# confirmation (POST /oauth/confirmations), and the client retries the SAME call with
# inputResponses and the requestState echoed back. Nothing has changed or been charged
# until that retry. The model never sees the token.
#
# requestState is attacker-controlled input (spec), so it is signed with the server
# key and binds the method, the tool, a keyed hash of the arguments, the principal
# (client, tenant, subscriber, run) and a short expiry. The token itself is still
# single-use (see CONFIRMATION TOKENS), which a requestState cannot guarantee.
#
# A client that did not declare elicitation support gets the plain error instead
# (the server MUST NOT send it a request it cannot fulfil); it can still send the
# token in X-Confirmation-Token or params._meta, as before.

_META_CAPS = "io.modelcontextprotocol/clientCapabilities"
_INPUT_KEY = "confirmation"
_STATE_TTL = 300


def _client_can_elicit(meta: dict[str, Any]) -> bool:
    caps = meta.get(_META_CAPS)
    el = caps.get("elicitation") if isinstance(caps, dict) else None
    return isinstance(el, dict) and (not el or "form" in el)


def _principal(client: ClientContext) -> list[Any]:
    return [client.client_id, client.tenant_id, client.subscriber_handle, client.run_id]


def _state_sign(client: ClientContext, name: str, args: dict[str, Any]) -> str:
    payload = {"m": "tools/call", "t": name, "a": _args_mac(name, client.subscriber_handle or "", args),
               "p": _principal(client), "exp": int(time.time()) + _STATE_TTL}
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
    return f"{body}.{_keyring.mac(body.encode())}"


def _state_valid(state: Any, client: ClientContext, name: str, args: dict[str, Any]) -> bool:
    if not (isinstance(state, str) and state.count(".") == 1 and _keyring.ready):
        return False
    body, mac = state.split(".")
    try:
        import hmac as _hmac
        if not _hmac.compare_digest(mac, _keyring.mac(body.encode())):
            return False
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        return (payload.get("m") == "tools/call" and payload.get("t") == name
                and payload.get("p") == _principal(client) and int(payload.get("exp", 0)) >= time.time()
                and _hmac.compare_digest(str(payload.get("a")), _args_mac(name, client.subscriber_handle or "", args)))
    except Exception:
        return False


def _confirmation_request(name: str) -> dict[str, Any]:
    return {_INPUT_KEY: {"method": "elicitation/create", "params": {
        "mode": "form",
        "message": f"A person must approve {name} in the CreditCliq app before it can run. "
                   "Provide the single-use confirmation token the app issued.",
        "requestedSchema": {"type": "object",
                            "properties": {"confirmation_token": {"type": "string"}},
                            "required": ["confirmation_token"]}}}}


def _token_from_responses(responses: Any) -> tuple[Optional[str], bool]:
    """(token, declined). Anything unrecognised is treated as no answer."""
    r = responses.get(_INPUT_KEY) if isinstance(responses, dict) else None
    if not isinstance(r, dict):
        return None, False
    if r.get("action") in ("decline", "cancel"):
        return None, True
    content = r.get("content")
    tok = content.get("confirmation_token") if isinstance(content, dict) else None
    return (tok if isinstance(tok, str) and tok else None), False


@router.get("")
async def mcp_stream_not_offered():
    raise HTTPException(405, "This server does not offer an SSE stream", headers={"Allow": "POST"})


@router.post("", dependencies=[Depends(_check_origin)])
async def mcp_rpc(request: Request, client: ClientContext = Depends(require_client)):
    try:
        msg = await request.json()
    except Exception:
        return JSONResponse(_rpc_error(None, -32700, "Parse error"), status_code=400)
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        # Batches were dropped from the spec in 2025-06-18; not supported here.
        return JSONResponse(_rpc_error(None, -32600, "Invalid Request"), status_code=400)

    # Notifications (no id) and client responses need no reply body.
    if "id" not in msg or "method" not in msg:
        return Response(status_code=202)

    id_, method = msg["id"], msg["method"]
    params = msg.get("params") or {}
    if not isinstance(params, dict):
        return JSONResponse(_rpc_error(id_, -32602, "params must be an object"))

    meta_in = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    if meta_in.get("traceparent") is not None:
        _TRACE.set(None)
        bind_trace(meta_in.get("traceparent"), meta_in.get("tracestate"))

    modern, bad = _modern_preflight(request, id_, method, params)
    if bad is not None:
        return bad
    metrics.count("protocol", "modern" if modern else "legacy")

    def ok(i: Any, result: dict[str, Any]) -> dict[str, Any]:
        return _rpc_ok(i, _modern_result(result) if modern else result)

    if modern:
        if method == "server/discover":
            return JSONResponse(ok(id_, {
                "supportedVersions": _supported_versions(),
                "capabilities": {"tools": {"listChanged": False}},
                "instructions": _MCP_INSTRUCTIONS,
                "ttlMs": DISCOVER_TTL_MS,
                "cacheScope": "public",          # identical for every caller
            }))
        if method not in ("tools/list", "tools/call"):    # initialize and ping are gone
            return _modern_error(id_, 404, -32601, f"Method not found: {method}")

    if method == "initialize":
        wanted = params.get("protocolVersion")
        version = wanted if wanted in MCP_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSIONS[0]
        info = ServerInfo()
        return JSONResponse(_rpc_ok(id_, {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": info.name, "version": info.version},
            "instructions": _MCP_INSTRUCTIONS,
        }))

    if method == "ping":
        return JSONResponse(_rpc_ok(id_, {}))

    if method == "tools/list":
        visible = [t for t in TOOLS if tool_visible(client, t["name"])]
        listing: dict[str, Any] = {"tools": visible}
        if modern:       # TOOLS is a fixed list, so the order is deterministic
            listing.update(ttlMs=_env_int("MCP_TOOLS_LIST_TTL_MS", 60000), cacheScope="private")
        return JSONResponse(ok(id_, listing))

    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return JSONResponse(_rpc_error(id_, -32602, "name and arguments are required"))
        # A tool the token cannot call is reported as unknown, matching tools/list.
        if name not in TOOL_INDEX or not tool_visible(client, name):
            _audit_http_denial(client, [name], "unknown_tool")
            return JSONResponse(_rpc_error(id_, -32602, f"Unknown tool: {name}"))
        await enforce_rate_limit(client, tools=[name])
        logger.info("MCP tools/call %s by client %s", name, client.client_id)
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        confirmation = request.headers.get("x-confirmation-token") or (
            meta.get(CONFIRM_META_KEY) if isinstance(meta.get(CONFIRM_META_KEY), str) else None)
        if modern and ("inputResponses" in params or "requestState" in params):
            # A retry. The state must be ours, for this call and this caller, or it is rejected.
            if not _state_valid(params.get("requestState"), client, name, args):
                return JSONResponse(_rpc_error(id_, -32602, "Invalid or expired requestState"))
            token, declined = _token_from_responses(params.get("inputResponses"))
            if declined:
                return JSONResponse(ok(id_, {
                    "content": [{"type": "text", "text": json.dumps(
                        {"error": "The person declined the action", "code": "confirmation_declined",
                         "retryable": False})}],
                    "structuredContent": {"error": "The person declined the action",
                                          "code": "confirmation_declined", "retryable": False},
                    "isError": True}))
            confirmation = confirmation or token
        res = await execute_tool(
            name, args, business_id=client.tenant_id, client=client,
            idempotency_key=request.headers.get("idempotency-key") or meta.get("idempotencyKey"),
            confirmation=confirmation)
        if (modern and not res["success"] and res.get("error_code") == "confirmation_required"
                and _client_can_elicit(meta) and _keyring.ready):
            return JSONResponse(ok(id_, {
                "resultType": "input_required",
                "inputRequests": _confirmation_request(name),
                "requestState": _state_sign(client, name, args)}))
        if res["success"]:
            payload = res["result"] if isinstance(res["result"], dict) else {"result": res["result"]}
        else:
            payload = {
                "error": res["error"],
                "code": res.get("error_code"),
                "retryable": res.get("retryable"),
                "request_id": res.get("request_id"),
            }
        return JSONResponse(ok(id_, {
            "content": [{"type": "text", "text": json.dumps(payload, default=str)}],
            "structuredContent": payload,
            "isError": not res["success"],
        }))