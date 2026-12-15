r"""MCP live test, no CreditChek needed.

Real: the CC_MCP FastAPI routes, real OAuth (signed JWTs, issuer, signing key, client registry),
      the policy engine and audit hook, and a subscriber directory that reads your real
      demo_subscribers_data in Mongo.
Not used yet: bureau pulls (they need the vault + snapshot adapters; next step).

    pytest e2e\test_mcp_live.py -s
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

READ_TOOL = "subscriber.get_cycle_context"
PULL_TOOL = "credit.pull_score"
SNAP_TOOL = "credit.get_snapshot_diff"
PACK_TOOL = "credit.get_answer_pack"
TOOLS = [READ_TOOL, PULL_TOOL, SNAP_TOOL, PACK_TOOL]


def _need(name):
    v = os.environ.get(name)
    if not v:
        pytest.skip(f"{name} is not set")
    return v


def find_key(obj, key):
    """First value stored under `key` anywhere in a JSON structure."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def as_day(v):
    if v is None:
        return None
    if hasattr(v, "date"):
        return v.date().isoformat()
    return str(v)[:10]


class MongoDirectory:
    """CC_MCP SubscriberDirectory port over your demo subscribers (handle = subscriber_id)."""

    def __init__(self, subs, snapshots):
        self._subs, self._snaps = subs, snapshots

    async def cycle_context(self, subscriber_handle):
        d = await asyncio.to_thread(self._subs.find_one, {"subscriber_id": subscriber_handle})
        if not d:
            return None
        snap = await asyncio.to_thread(self._snaps.find_one, {"subscriber_id": subscriber_handle},
                                       sort=[("_id", -1)])
        return {
            "plan": str(d.get("plan") or "").lower(),
            "subscription_active": d.get("subscription_status") == "active",
            "cycle_day": d.get("cycle_day"),
            "bureaus": ["CRC"],
            "last_snapshot_date": as_day((snap or {}).get("snapshot_date")),
        }


class Registry:
    def __init__(self, *clients):
        self._c = {c.client_id: c for c in clients}

    def get(self, client_id):
        return self._c.get(client_id)


@pytest.fixture(scope="module")
def mcp():
    from pymongo import MongoClient
    uri, dbname = _need("MONGO_URI"), _need("MONGO_DB")
    try:
        mongo = MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, tz_aware=True)[dbname]
        subs = mongo[os.environ.get("SUBSCRIBERS_COLLECTION", "subscribers")]
        seeded = list(subs.find({"_test_seeded": True, "subscription_status": "active"}))
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"MongoDB unreachable ({type(e).__name__}); check your network or DNS and run the service check")
    by_plan = {}
    for s in seeded:
        by_plan.setdefault(str(s.get("plan")).lower(), s)
    if len(by_plan) < 2:
        pytest.skip("need two active seeded subscribers on different plans")
    (_, a), (_, b) = list(by_plan.items())[:2]

    from CC_MCP.auth import generate_signing_key_pem, generate_client_secret
    pem = generate_signing_key_pem()
    env = {
        "MCP_ENVIRONMENT": "dev",
        "MCP_OAUTH_ISSUER": "https://mcp.e2e.test",
        "MCP_RESOURCE_URI": "https://mcp.e2e.test/mcp",
        "MCP_SIGNING_KEY_PEM": pem,
        "MCP_CACHE_TTL_SECONDS": "0",
        "MCP_STOP_REFRESH_MS": "50",          # re-read stop switches almost immediately in the test
    }
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)

    import CC_MCP
    from CC_MCP import auth, policy, ports
    from CC_MCP.auth import ClientType, OAuthClient, mint_access_token
    from CC_MCP.server import ToolCallRequest
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    auth._keyring.reset()
    _, digest = generate_client_secret()
    agent = OAuthClient(
        client_id="e2e-agent", client_type=ClientType.CREDITCLIQ_AGENT, tenant_id="creditcliq", environment="live",
        allowed_scopes=["subscriber:read", "credit:pull", "credit:facts"],
        secret_sha256=[digest], allowed_tools=TOOLS,
    )
    auth.set_oauth_client_registry(Registry(agent))
    from e2e.mongo_ports import MongoSnapshots
    ports.set_subscriber_directory(MongoDirectory(subs, mongo["runner_bureau_snapshots"]))
    ports.set_snapshot_store(MongoSnapshots(mongo["runner_bureau_snapshots"]))
    ledger = policy.InMemoryConsentLedger()
    policy.set_consent_ledger(ledger)
    snap_scope, pack_scope = policy._consent_scope(SNAP_TOOL), policy._consent_scope(PACK_TOOL)
    with_snap = set(mongo["runner_bureau_snapshots"].distinct("subscriber_id"))
    c = next((x for x in seeded if x["subscriber_id"] in with_snap), None)

    events: list = []
    policy.set_audit_sink(events.append)

    app = FastAPI()
    app.include_router(CC_MCP.router)
    app.include_router(CC_MCP.well_known_router)

    fields = ToolCallRequest.model_fields
    name_key = "tool_name" if "tool_name" in fields else ("name" if "name" in fields else "tool")
    args_key = "arguments" if "arguments" in fields else "args"

    def token(handle, scopes, plan, tools=None, max_ttl=None):
        tok, _, _ = mint_access_token(agent, scopes, subscriber_handle=handle, run_id="e2e-run-1",
                                      tools=tools if tools is not None else TOOLS, plan=plan, max_ttl=max_ttl)
        return tok

    with TestClient(app) as client:
        def call(tool, args=None, tok=None):
            headers = {"Authorization": f"Bearer {tok}"} if tok else {}
            return client.post("/mcp/call", json={name_key: tool, args_key: args or {}}, headers=headers)

        yield SimpleNamespace(call=call, token=token, events=events, policy=policy,
                              a=a, b=b, c=c, ledger=ledger, snap_scope=snap_scope, pack_scope=pack_scope,
                              client=client, agent=agent)

    policy.set_audit_sink(None)
    policy.set_consent_ledger(None)
    ports.set_snapshot_store(None)
    ports.set_subscriber_directory(None)
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def body(resp):
    try:
        return resp.json()
    except Exception:
        return {}


def succeeded(resp):
    b = body(resp)
    return resp.status_code == 200 and b.get("success") is True


def plan_of(resp):
    return find_key(body(resp), "plan")


# ---- tests, in plain words ------------------------------------------------------
def test_an_agent_reads_the_plan_and_cycle_day_of_its_own_subscriber(mcp):
    tok = mcp.token(mcp.a["subscriber_id"], ["subscriber:read"], str(mcp.a["plan"]).lower())
    r = mcp.call(READ_TOOL, tok=tok)
    assert succeeded(r), f"{r.status_code}: {r.text[:400]}"
    assert plan_of(r) == str(mcp.a["plan"]).lower(), r.text[:400]
    assert find_key(body(r), "cycle_day") == mcp.a.get("cycle_day")


def test_an_agent_cannot_read_a_different_subscribers_context(mcp):
    tok = mcp.token(mcp.a["subscriber_id"], ["subscriber:read"], str(mcp.a["plan"]).lower())
    control = mcp.call(READ_TOOL, tok=tok)          # the same token CAN read its own subscriber
    assert succeeded(control), f"control call failed: {control.status_code} {control.text[:300]}"
    r = mcp.call(READ_TOOL, args={"subscriber_handle": mcp.b["subscriber_id"]}, tok=tok)
    if succeeded(r):
        assert plan_of(r) == str(mcp.a["plan"]).lower(), "returned the OTHER subscriber's plan"
    else:
        # this server refuses at tool level (HTTP 200, success:false), not with an HTTP error
        print("\n  refusal:", body(r).get("error_code"), "-", body(r).get("error"))
        assert not succeeded(r) and body(r).get("result") is None, r.text[:400]


def test_a_token_without_the_pull_scope_cannot_pull_a_score(mcp):
    tok = mcp.token(mcp.a["subscriber_id"], ["subscriber:read"], str(mcp.a["plan"]).lower())
    r = mcp.call(PULL_TOOL, args={"bureau": "CRC"}, tok=tok)
    text = r.text.lower()
    assert not succeeded(r), f"the pull was served: {r.text[:300]}"
    assert "snapshot_saved" not in text and '"score"' not in text, r.text[:400]
    # it must be refused FOR the missing scope, not fail for some unrelated reason
    refused = r.status_code in (401, 403) or any(w in text for w in ("scope", "denied", "forbidden", "not permitted", "not allowed"))
    assert refused, f"{r.status_code}: {r.text[:400]}"


def test_a_forged_token_gets_nothing(mcp):
    r = mcp.call(READ_TOOL, tok="not.a.real.token")
    assert r.status_code in (401, 403), r.text[:300]


def test_a_call_with_no_token_gets_nothing(mcp):
    r = mcp.call(READ_TOOL)
    assert r.status_code in (401, 403), r.text[:300]


def test_the_audit_hook_records_the_calls(mcp):
    mcp.events.clear()
    tok = mcp.token(mcp.a["subscriber_id"], ["subscriber:read"], str(mcp.a["plan"]).lower())
    mcp.call(READ_TOOL, tok=tok)
    mcp.call(PULL_TOOL, args={"bureau": "CRC"}, tok=tok)
    time.sleep(0.3)
    assert mcp.events, "no audit event was recorded"
    blob = json.dumps(mcp.events, default=str)
    assert READ_TOOL in blob
    for e in mcp.events:
        print(f"\n  audit: tool={e.get('tool')} decision={e.get('decision')} outcome={e.get('outcome')}")


def _run(x):
    """set_stop / clear_all_stops may be plain or async; handle both."""
    import inspect
    if inspect.isawaitable(x):
        asyncio.run(x)


STOP_LEVELS = ["global", "tenant:creditcliq", "client:e2e-agent", "type:creditcliq_agent", f"tool:{READ_TOOL}"]


@pytest.mark.parametrize("key", STOP_LEVELS)
def test_every_level_of_stop_switch_blocks_the_tool_and_it_comes_back(mcp, key):
    tok = mcp.token(mcp.a["subscriber_id"], ["subscriber:read"], str(mcp.a["plan"]).lower())
    first = mcp.call(READ_TOOL, tok=tok)
    assert succeeded(first), first.text[:300]
    _run(mcp.policy.set_stop(key, "e2e kill-switch test"))
    try:
        r = mcp.call(READ_TOOL, tok=tok)
        assert not succeeded(r), f"stop '{key}' did not stop the tool"
    finally:
        _run(mcp.policy.clear_all_stops())
    assert succeeded(mcp.call(READ_TOOL, tok=tok)), "tool did not come back after the switch was cleared"


def test_a_stop_on_a_different_tool_does_not_block_this_one(mcp):
    tok = mcp.token(mcp.a["subscriber_id"], ["subscriber:read"], str(mcp.a["plan"]).lower())
    _run(mcp.policy.set_stop(f"tool:{PULL_TOOL}", "e2e unrelated stop"))
    try:
        r = mcp.call(READ_TOOL, tok=tok)
        assert succeeded(r), f"an unrelated stop blocked this tool: {r.text[:300]}"
    finally:
        _run(mcp.policy.clear_all_stops())


# ---- consent and the concierge/MCP contract ------------------------------------------
def _need_snapshot_subscriber(mcp):
    if mcp.c is None:
        pytest.skip("no seeded subscriber has a stored snapshot yet (run the live pipeline first)")
    return mcp.c


def _facts_token(mcp, sub):
    return mcp.token(sub["subscriber_id"], ["credit:facts"], str(sub["plan"]).lower())


def test_consent_gates_stored_credit_facts_in_both_directions(mcp):
    sub = _need_snapshot_subscriber(mcp)
    sid, tok = sub["subscriber_id"], _facts_token(mcp, sub)
    if mcp.snap_scope:
        mcp.ledger.grant(sid, mcp.snap_scope)
    served = mcp.call(SNAP_TOOL, tok=tok)
    assert succeeded(served), f"with consent: {served.text[:300]}"
    assert find_key(body(served), "score") is not None

    if mcp.snap_scope:
        mcp.ledger.revoke(sid, mcp.snap_scope)
        refused = mcp.call(SNAP_TOOL, tok=tok)
        assert not succeeded(refused), "stored facts were served after consent was withdrawn"
        assert body(refused).get("error_code") == "consent_required", refused.text[:300]

        mcp.ledger.grant(sid, mcp.snap_scope)
        assert succeeded(mcp.call(SNAP_TOOL, tok=tok)), "facts did not come back after consent was restored"


def test_the_concierges_answer_pack_request_is_accepted_by_mcp(mcp):
    """The concierge calls credit.get_answer_pack with NO arguments (agents/concierge/agent.py).
    MCP requires an 'intent'. Until the two agree, the assistant can never use the answer-pack tool."""
    sub = _need_snapshot_subscriber(mcp)
    for sc in (mcp.snap_scope, mcp.pack_scope):
        if sc:
            mcp.ledger.grant(sub["subscriber_id"], sc)
    r = mcp.call(PACK_TOOL, args={}, tok=_facts_token(mcp, sub))
    assert body(r).get("error_code") != "invalid_input", (
        f"MCP rejects the call exactly as the concierge makes it: {body(r).get('error')}")


def test_stored_scores_are_returned_as_whole_numbers(mcp):
    """A customer should read 'your score is 594', not 'your score is 594.0'."""
    sub = _need_snapshot_subscriber(mcp)
    if mcp.snap_scope:
        mcp.ledger.grant(sub["subscriber_id"], mcp.snap_scope)
    r = mcp.call(SNAP_TOOL, tok=_facts_token(mcp, sub))
    assert succeeded(r), r.text[:300]
    score = find_key(body(r), "score")
    assert isinstance(score, int) and not isinstance(score, bool), f"score came back as {score!r}"


# ---- edge cases ---------------------------------------------------------------------
def _own_token(mcp, **kw):
    return mcp.token(mcp.a["subscriber_id"], kw.pop("scopes", ["subscriber:read"]), str(mcp.a["plan"]).lower(), **kw)


def test_an_expired_token_gets_nothing(mcp):
    tok = _own_token(mcp, max_ttl=1)
    assert succeeded(mcp.call(READ_TOOL, tok=tok)), "the short-lived token should work at first"
    time.sleep(2.5)
    r = mcp.call(READ_TOOL, tok=tok)
    assert r.status_code in (401, 403), f"expired token was accepted: {r.status_code} {r.text[:200]}"


def test_a_tool_missing_from_the_tokens_own_tool_list_is_refused(mcp):
    tok = _own_token(mcp, scopes=["subscriber:read", "credit:facts"], tools=[READ_TOOL])
    assert succeeded(mcp.call(READ_TOOL, tok=tok)), "control: the listed tool must work"
    r = mcp.call(SNAP_TOOL, tok=tok)
    assert not succeeded(r), f"a tool outside the token's list was served: {r.text[:200]}"


def test_an_unknown_tool_is_refused_cleanly(mcp):
    r = mcp.call("nonexistent.tool", tok=_own_token(mcp))
    assert r.status_code < 500, f"server error on an unknown tool: {r.status_code}"
    assert not succeeded(r)


@pytest.mark.parametrize("name", ["subscriber_handle", "SubscriberHandle", "subscriber-id", "bvn", "BVN", "phone", "email"])
def test_an_agent_cannot_name_a_subject_whatever_the_spelling(mcp, name):
    r = mcp.call(READ_TOOL, args={name: "anything"}, tok=_own_token(mcp))
    assert not succeeded(r), f"'{name}' was accepted as an argument"
    assert body(r).get("error_code") == "subject_not_allowed", r.text[:300]


@pytest.mark.parametrize("bad", [{"bureau": 5}, {"bureau": "NOT_A_BUREAU"}, {"bureau": ["CRC"]}])
def test_a_malformed_argument_is_rejected_not_crashed(mcp, bad):
    sub = _need_snapshot_subscriber(mcp)
    if mcp.snap_scope:
        mcp.ledger.grant(sub["subscriber_id"], mcp.snap_scope)
    r = mcp.call(SNAP_TOOL, args=bad, tok=_facts_token(mcp, sub))
    assert r.status_code < 500, f"server error: {r.status_code}"
    assert not succeeded(r)
    assert body(r).get("error_code") == "invalid_input", r.text[:300]


def test_a_disabled_client_gets_nothing_and_recovers_when_re_enabled(mcp):
    tok = _own_token(mcp)
    assert succeeded(mcp.call(READ_TOOL, tok=tok))
    mcp.agent.disabled = True
    try:
        r = mcp.call(READ_TOOL, tok=tok)
        assert not succeeded(r), "a disabled client was still served"
    finally:
        mcp.agent.disabled = False
    assert succeeded(mcp.call(READ_TOOL, tok=tok)), "the client did not recover"


def test_a_subscriber_that_does_not_exist_is_not_found_not_a_crash(mcp):
    tok = mcp.token("SUB-DOES-NOT-EXIST", ["subscriber:read"], "plus")
    r = mcp.call(READ_TOOL, tok=tok)
    assert r.status_code < 500
    assert not succeeded(r), "data was returned for a subscriber that does not exist"