"""CC_MCP end to end, in-process. Nothing real is called and nothing is charged.

    pytest e2e\test_mcp_layer.py -q -s

What runs for real: the FastAPI routes from CC_MCP (auth -> policy -> tools -> redaction -> audit)
and a real HTTP call from the MCP layer to a FAKE CreditChek served on a local port.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest

SECRET = "e2e-business-token-secret-0123456789"
MARKER = "E2E-UPSTREAM-OK"            # appears only if the fake CreditChek answered
RAW_BVN = "22212345678"               # a made-up BVN used as the tool argument
TOOL = "credit_crc_individual"
OTHER_TOOL = "kyc_verify_bvn"


# ---- fake CreditChek -------------------------------------------------------
@pytest.fixture(scope="module")
def upstream():
    import uvicorn
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/credit/{path:path}")
    def credit(path: str):
        return {"status": True, "data": {"score": 618, "bureau": "CRC", "note": MARKER}}

    @app.get("/{rest:path}")
    def anything(rest: str):
        return {"status": True, "data": {"note": MARKER}}

    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True


# ---- the MCP app under test -------------------------------------------------
@pytest.fixture(scope="module")
def mcp(upstream):
    env = {
        "MCP_ENVIRONMENT": "dev",
        "BUSINESS_TOKEN_SECRET": SECRET,
        "CREDITCHEK_TOKEN": "e2e-fake-upstream-token",
        "CREDITCHEK_BASE_URL": upstream,
        "MCP_CACHE_TTL_SECONDS": "0",
        "MCP_RATE_LIMIT_PER_MIN": "5",
    }
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)

    import CC_MCP
    from CC_MCP import policy
    from CC_MCP.server import ToolCallRequest
    from CC_MCP.tools import _CREDIT_ROUTES
    from CC_MCP.auth import issue_business_token
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    events: list = []
    policy.set_audit_sink(events.append)

    app = FastAPI()
    app.include_router(CC_MCP.router)
    app.include_router(CC_MCP.well_known_router)

    fields = ToolCallRequest.model_fields
    name_key = "name" if "name" in fields else "tool"
    args_key = "arguments" if "arguments" in fields else "args"
    credit_arg = _CREDIT_ROUTES[TOOL][1]

    def token(business, allowed):
        return issue_business_token(business, business.upper(), allowed, ttl_seconds=600, secret=SECRET)

    with TestClient(app) as client:
        def call(tool, args=None, tok=None):
            headers = {"Authorization": f"Bearer {tok}"} if tok else {}
            body = {name_key: tool, args_key: args if args is not None else {credit_arg: RAW_BVN}}
            return client.post("/mcp/call", json=body, headers=headers)

        yield SimpleNamespace(client=client, call=call, token=token, events=events, policy=policy)

    policy.set_audit_sink(None)
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def served(resp) -> bool:
    """True only if the fake upstream's data actually reached the caller."""
    return resp.status_code == 200 and MARKER in resp.text


# ---- tests, in plain words ----------------------------------------------------
def test_server_introduces_itself_without_a_token(mcp):
    assert mcp.client.get("/mcp/info").status_code == 200


def test_a_caller_with_no_token_gets_nothing(mcp):
    r = mcp.call(TOOL)
    assert r.status_code in (401, 403), r.text
    assert MARKER not in r.text


def test_a_forged_token_gets_nothing(mcp):
    r = mcp.call(TOOL, tok="not.a.real.token")
    assert r.status_code in (401, 403), r.text
    assert MARKER not in r.text


def test_a_business_sees_only_the_tools_it_was_given(mcp):
    tok = mcp.token("biz-a", [TOOL])
    r = mcp.client.get("/mcp/tools", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200, r.text
    assert TOOL in r.text
    assert OTHER_TOOL not in r.text, "tool outside the allow-list is visible"


def test_an_allowed_lookup_returns_the_bureau_data(mcp):
    r = mcp.call(TOOL, tok=mcp.token("biz-a", [TOOL]))
    assert served(r), f"{r.status_code}: {r.text[:500]}"
    assert "618" in r.text


def test_a_tool_outside_the_allow_list_is_refused_and_returns_no_data(mcp):
    r = mcp.call(OTHER_TOOL, args={"bvn": RAW_BVN}, tok=mcp.token("biz-a", [TOOL]))
    assert not served(r), r.text[:500]


def test_the_audit_log_records_the_call_without_the_raw_bvn(mcp):
    mcp.events.clear()
    mcp.call(TOOL, tok=mcp.token("biz-audit", [TOOL]))
    time.sleep(0.2)
    assert mcp.events, "no audit event was recorded for the call"
    blob = json.dumps(mcp.events, default=str)
    assert TOOL in blob
    assert RAW_BVN not in blob, "raw BVN reached the audit log"


def test_the_stop_switch_blocks_the_tool_for_everyone(mcp):
    tok = mcp.token("biz-stop", [TOOL])
    assert served(mcp.call(TOOL, tok=tok))
    mcp.policy.set_stop(TOOL, "e2e kill-switch test")
    try:
        r = mcp.call(TOOL, tok=tok)
        assert not served(r), "stopped tool still answered"
    finally:
        mcp.policy.clear_all_stops()
    assert served(mcp.call(TOOL, tok=tok)), "tool did not come back after the switch was cleared"


def test_a_noisy_caller_is_rate_limited(mcp):
    tok = mcp.token("biz-noisy", [TOOL])
    codes = [mcp.call(TOOL, tok=tok).status_code for _ in range(10)]
    assert 429 in codes, f"never rate limited: {codes}"