r"""Be a CreditCliq subscriber. Pick a demo subscriber and use the product the way they would.

    python e2e\subscriber.py

Every action prints the EVIDENCE the system left behind (MCP audit events, decision-log rows,
saved recommendations, audit-log rows), and "Behind the scenes" shows which components this
session has actually exercised, based on that evidence, not on a checklist.

Real in this session:  Mongo, vault, report cluster, the runner/orchestrator pipeline, the MCP
                       layer (real OAuth, policy, audit hook), the Postgres audit log.
Sample data / scripted model:  the repayment coach and identity guardian use the built-in sample
                       subscriber. The chat gets its facts from the MCP server (real Mongo data); the
                       model writing the words is scripted.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONUTF8", "1")

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

sys.path.insert(0, str(HERE))
from mongo_ports import MongoRepayments, MongoSnapshots  # noqa: E402

READ_TOOL = "subscriber.get_cycle_context"
PULL_TOOL = "credit.pull_score"
CHAT_TOOLS = ["credit.get_snapshot_diff", "credit.get_answer_pack", "repayment.get_schedule"]
ALL_TOOLS = [READ_TOOL, PULL_TOOL, *CHAT_TOOLS]
CHAT_SCOPES = ["subscriber:read", "credit:facts", "repayment:read"]
PLAN_MAP = {"BASIC": "entry", "PLUS": "standard", "PRO": "top"}      # assumption: demo plan -> concierge plan tier
EVIDENCE: dict[str, int] = {}

USAGE_FILE = HERE / "session_usage.jsonl"
LOCAL_URL = os.environ.get("E2E_LLM_URL", "http://127.0.0.1:8080")
DEAD_URL = "http://127.0.0.1:9"                       # nothing listens here: simulates the local model being down
MODE_NAMES = {"1": "templates only (no model)", "2": "local model through the gateway",
              "3": "local model, Gemini as fallback", "4": "Gemini only (the local model is skipped)"}
STATE: dict = {"dispatcher": None, "gateway": None, "mode": "1", "dead": False, "seen": 0}
MODEL_STATS: dict[str, int] = {}


def local_up(url):
    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen(url.rstrip("/") + "/health", timeout=3)
        return True
    except urllib.error.HTTPError as e:
        return e.code != 503                          # 503 = still loading the model
    except Exception:                                 # noqa: BLE001
        return False


def set_mode(mode, dead=False):
    if mode == "1":
        from orchestrator.test_agent_workflow import _dispatcher
        STATE.update(dispatcher=_dispatcher()[0], gateway=None, mode="1", dead=False)
        return
    from model_gateway.gateway import GatewayConfig, ModelGateway
    from orchestrator.agent_workflow import AgentWorkflowDispatcher
    cfg = GatewayConfig(local_url=DEAD_URL if (dead or mode == "4") else LOCAL_URL,
                        external_model=os.environ.get("GEMINI_MODEL") if mode in ("3", "4") else None,
                        usage_path=str(USAGE_FILE))
    gw = ModelGateway.from_config(cfg, on_alert=lambda e: print("    ALERT:", e.get("reason")))
    STATE.update(dispatcher=AgentWorkflowDispatcher(lambda agent, pv: gw.client(agent, pv)),
                 gateway=gw, mode=mode, dead=dead)


def choose_model(initial=False):
    print("\nWhich model should the agents use?")
    for k, v in MODE_NAMES.items():
        print(f"  {k}. {v}")
    if not initial:
        print("  d. simulate the local model being DOWN (toggle; needs mode 2 or 3)")
    pick = input("Model [1]: " if initial else "> ").strip().lower() or ("1" if initial else STATE["mode"])
    if pick == "d" and not initial:
        if STATE["mode"] in ("1", "4"):
            print("  Pick mode 2 or 3 first; modes 1 and 4 do not use the local model.")
            return
        set_mode(STATE["mode"], not STATE["dead"])
        print(f"  the local model is now {'SIMULATED DOWN' if STATE['dead'] else 'back to normal'}")
        return
    if pick not in MODE_NAMES:
        print("  unchanged")
        return
    if pick in ("3", "4"):
        if not (os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL")):
            print("  GEMINI_API_KEY / GEMINI_MODEL are not set; model unchanged.")
            return
        ok = input("  In this mode Gemini can receive the assistant's prompt, which includes the picked "
                   "subscriber's score facts. Allow? [y/N] ").strip().lower()
        if ok != "y":
            print("  not allowed; model unchanged.")
            return
    set_mode(pick)
    if pick in ("2", "3") and not local_up(LOCAL_URL):
        print(f"  WARNING: the local model is not answering at {LOCAL_URL}. Start llama-server, or expect fallback / template wording.")
    print(f"  model: {MODE_NAMES[pick]}" + (f"  [Gemini model id: {os.environ.get('GEMINI_MODEL')}]" if pick in ("3", "4") else ""))


def usage_new():
    if not USAGE_FILE.exists():
        return []
    lines = USAGE_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    new, STATE["seen"] = lines[STATE["seen"]:], len(lines)
    out = []
    for ln in new:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if STATE["mode"] == "4" and e.get("route") == "local" and e.get("ok") is False:
            continue                                  # mode 4 skips the local model on purpose; its refused attempt is noise
        out.append(e)
        MODEL_STATS["calls"] = MODEL_STATS.get("calls", 0) + 1
        MODEL_STATS[str(e.get("route"))] = MODEL_STATS.get(str(e.get("route")), 0) + 1
        if e.get("escalated"):
            MODEL_STATS["escalated"] = MODEL_STATS.get("escalated", 0) + 1
        if e.get("ok") is False:
            MODEL_STATS["failed"] = MODEL_STATS.get("failed", 0) + 1
        MODEL_STATS["tokens_in"] = MODEL_STATS.get("tokens_in", 0) + int(e.get("input_tokens") or 0)
        MODEL_STATS["tokens_out"] = MODEL_STATS.get("tokens_out", 0) + int(e.get("output_tokens") or 0)
    return out


def show_model():
    if STATE["mode"] == "1":
        print("    model: none; the agents used their template wording")
        return
    events = usage_new()
    if not events:
        print("    model: the gateway recorded no call for this step")
    for e in events:
        print(f"    model: {e.get('agent')} -> {e.get('route')} ({e.get('reason')}) ok={e.get('ok')} "
              f"tokens {e.get('input_tokens')}/{e.get('output_tokens')} {e.get('latency_ms')} ms"
              + ("  ESCALATED" if e.get("escalated") else ""))


def note(kind: str, n: int = 1):
    EVIDENCE[kind] = EVIDENCE.get(kind, 0) + n


def find_key(obj, key):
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
    return v.date().isoformat() if hasattr(v, "date") else str(v)[:10]


# ---- connections ---------------------------------------------------------------
def connect():
    from pymongo import MongoClient
    uri, name = os.environ["MONGO_URI"], os.environ["MONGO_DB"]
    db = MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, tz_aware=True)[name]
    db.command("ping")
    return db


def audit_rows():
    url = os.environ.get("AUDIT_DATABASE_URL")
    if not url:
        return None
    try:
        import psycopg
        with psycopg.connect(url, connect_timeout=5) as conn:
            return conn.execute('select count(*) from "audit_log"').fetchone()[0]
    except Exception:                                         # noqa: BLE001
        return None


class MongoDirectory:
    def __init__(self, subs, snaps):
        self._subs, self._snaps = subs, snaps

    async def cycle_context(self, handle):
        d = await asyncio.to_thread(self._subs.find_one, {"subscriber_id": handle})
        if not d:
            return None
        snap = await asyncio.to_thread(self._snaps.find_one, {"subscriber_id": handle}, sort=[("_id", -1)])
        return {"plan": str(d.get("plan") or "").lower(), "subscription_active": d.get("subscription_status") == "active",
                "cycle_day": d.get("cycle_day"), "bureaus": ["CRC"],
                "last_snapshot_date": as_day((snap or {}).get("snapshot_date"))}


def start_mcp(db):
    from CC_MCP.auth import generate_signing_key_pem, generate_client_secret
    os.environ.update({
        "MCP_ENVIRONMENT": "dev", "MCP_OAUTH_ISSUER": "https://mcp.session.test",
        "MCP_RESOURCE_URI": "https://mcp.session.test/mcp", "MCP_SIGNING_KEY_PEM": generate_signing_key_pem(),
        "MCP_CACHE_TTL_SECONDS": "0",
    })
    import CC_MCP
    from CC_MCP import auth, policy, ports
    from CC_MCP.auth import ClientType, OAuthClient, mint_access_token
    from CC_MCP.server import ToolCallRequest
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    auth._keyring.reset()
    _, digest = generate_client_secret()
    agent = OAuthClient(client_id="session-agent", client_type=ClientType.CREDITCLIQ_AGENT, tenant_id="creditcliq",
                        environment="live", allowed_scopes=["subscriber:read", "credit:pull", "credit:facts", "repayment:read"],
                        secret_sha256=[digest], allowed_tools=ALL_TOOLS)

    class Registry:
        def get(self, cid):
            return agent if cid == agent.client_id else None

    auth.set_oauth_client_registry(Registry())
    subs_col = db[os.environ.get("SUBSCRIBERS_COLLECTION", "subscribers")]
    ports.set_subscriber_directory(MongoDirectory(subs_col, db["runner_bureau_snapshots"]))
    ports.set_snapshot_store(MongoSnapshots(db["runner_bureau_snapshots"]))
    from pymongo import MongoClient
    rb_uri = os.environ.get("REBOUND_MONGO_URI") or os.environ["MONGO_URI"]
    rb_db = MongoClient(rb_uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, tz_aware=True)[
        os.environ.get("REBOUND_MONGO_DB") or os.environ["MONGO_DB"]]
    ports.set_repayment_store(MongoRepayments(subs_col, rb_db[os.environ.get("REBOUND_COLLECTION", "rebound_repayment_schedules")]))
    events: list = []
    policy.set_audit_sink(events.append)
    app = FastAPI()
    app.include_router(CC_MCP.router)
    app.include_router(CC_MCP.well_known_router)
    client = TestClient(app)
    fields = ToolCallRequest.model_fields
    name_key = "tool_name" if "tool_name" in fields else "tool"

    def call(sub, tool, scopes, args=None):
        tok, _, _ = mint_access_token(agent, scopes, subscriber_handle=sub["subscriber_id"], run_id="session-run",
                                      tools=ALL_TOOLS, plan=str(sub.get("plan")).lower())
        r = client.post("/mcp/call", json={name_key: tool, "arguments": args or {}},
                        headers={"Authorization": f"Bearer {tok}"})
        time.sleep(0.2)
        try:
            return r.json()
        except Exception:                                      # noqa: BLE001
            return {"success": False, "error": r.text[:200]}

    # consent: the server refuses stored credit facts unless the subscriber has consented
    ledger = policy.InMemoryConsentLedger()
    policy.set_consent_ledger(ledger)
    consent_scopes = sorted({sc for sc in (policy._consent_scope(t) for t in ALL_TOOLS) if sc})

    def consent(subscriber_id, on):
        for sc in consent_scopes:
            ledger.grant(subscriber_id, sc) if on else ledger.revoke(subscriber_id, sc)
        note("consent_changes")

    return SimpleNamespace(call=call, events=events, consent=consent, consent_scopes=consent_scopes)


def show_audit(mcp, start):
    new = mcp.events[start:]
    note("mcp_audit_events", len(new))
    for e in new:
        d = e.get("decision") or {}
        verdict = "ALLOWED" if d.get("allow") else f"REFUSED ({d.get('code')})"
        o = e.get("outcome") or {}
        result = "tool succeeded" if o.get("success") else f"tool returned {o.get('error_code')}"
        print(f"    audit: {e.get('tool')} -> policy {verdict}; {result}; checks run: {len(d.get('checks') or [])}")


# ---- actions ---------------------------------------------------------------------
def my_account(mcp, sub):
    start = len(mcp.events)
    out = mcp.call(sub, READ_TOOL, ["subscriber:read"])
    res = out.get("result") or {}
    print(f"\n  The app asks 'what is my plan and cycle?' (through the MCP server, with this subscriber's token)")
    print(f"    success={out.get('success')}  plan={res.get('plan')}  active={res.get('subscription_active')}  "
          f"cycle_day={res.get('cycle_day')}  last_snapshot={res.get('last_snapshot_date')}")
    if not out.get("success"):
        print("    error:", out.get("error_code"), out.get("error"))
    note("mcp_reads")
    show_audit(mcp, start)


def forbidden(mcp, sub, other):
    print("\n  Someone tries things this subscriber should not be able to do:")
    start = len(mcp.events)
    r1 = mcp.call(sub, READ_TOOL, ["subscriber:read"], {"subscriber_handle": other["subscriber_id"]})
    print(f"    read another subscriber's data  -> {'REFUSED: ' + str(r1.get('error_code')) if not r1.get('success') else 'SERVED (problem!)'}")
    r2 = mcp.call(sub, PULL_TOOL, ["subscriber:read"], {"bureau": "CRC"})
    print(f"    pull a paid score without the pull permission -> {'REFUSED: ' + str(r2.get('error_code')) if not r2.get('success') else 'SERVED (problem!)'}")
    note("mcp_refusals", 2)
    show_audit(mcp, start)


def monthly_review(db, sub):
    from bson import ObjectId
    sid, day = sub["subscriber_id"], as_day(sub.get("next_run_date"))
    recs = db[os.environ.get("RECOMMENDATIONS_COLLECTION", "runner_recommendations")]
    if input("  Clear this subscriber's earlier recommendations so the review can send again? [y/N] ").strip().lower() == "y":
        print("   removed", recs.delete_many({"subscriber_id": sid}).deleted_count)
    before_audit = audit_rows()
    t0 = datetime.now(timezone.utc)
    cmd = [sys.executable, "runner.py", "--date", day, "--only", sid, "--write", "--use-vault", "--llm", "fake"]
    print(f"\n  Month-end review for {sid} (run date {day}) ... this takes about a minute")
    print("  (the runner's recommendation writer runs with --llm fake; the runner has no gateway option yet, so this step does not use the model you chose)")
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=900)
    print(("   " + p.stdout[-1000:].replace("\n", "\n   ")) if p.stdout else "")
    if p.returncode != 0:
        print("   runner failed:", p.stderr[-600:])
        return
    note("runner_runs")
    oid = {"$gte": ObjectId.from_datetime(t0)}
    row = db[os.environ.get("DECISION_LOG_COLLECTION", "runner_decision_log")].find_one(
        {"subscriber_id": sid, "run_date": day, "_id": oid}, sort=[("_id", -1)])
    if row:
        note("decision_rows")
        print(f"  Decision log: outcome={row.get('outcome')} reasons={row.get('reasons')} "
              f"fired={row.get('triggers_fired')} sent={row.get('triggers_sent')} notes={row.get('notes')}")
    else:
        print("  Decision log: no row written for this subscriber in this run")
    saved = list(recs.find({"subscriber_id": sid, "_id": oid}))
    note("recommendations_saved", len(saved))
    for r in saved:
        print(f"  Saved recommendation (draft): trigger={r.get('trigger') or r.get('trigger_code')} state={r.get('state')} "
              f"title={r.get('title')}")
    if not saved:
        print("  No recommendation was saved for this subscriber.")
    after_audit = audit_rows()
    if before_audit is not None and after_audit is not None:
        print(f"  Postgres audit log: {after_audit - before_audit} new row(s)")
        note("postgres_audit_rows", max(after_audit - before_audit, 0))


def agents():
    from orchestrator.agent_workflow import AgentPlaybook
    from orchestrator.subscriber_adapters import SYNTHETIC_SUBSCRIBER_TOKEN, sample_subscriber_adapters
    if STATE["dispatcher"] is None:
        set_mode("1")
    return AgentPlaybook, STATE["dispatcher"], sample_subscriber_adapters(), SYNTHETIC_SUBSCRIBER_TOKEN


def run_agent(agent_value, **kw):
    _, dispatcher, adapters, tok = agents()
    out = dispatcher.dispatch_subscriber(agent_value, tok, adapters, **kw)
    note("agent_runs")
    return out


def pretty(out):
    for key in ("answer", "reply", "message", "text", "body"):
        v = find_key(out, key)
        if isinstance(v, str) and v:
            return v
    return json.dumps(out, indent=2, default=str, ensure_ascii=False)[:2500]


def mcp_chat(mcp, sub, first=None):
    """Chat as the picked subscriber. The concierge's tools are served by the MCP server, from real Mongo data."""
    import agents.concierge.agent as concierge
    _, dispatcher, _, _ = agents()
    plan = concierge.PlanTier(PLAN_MAP.get(str(sub.get("plan")).upper(), "standard"))
    problems: list[str] = []
    called: list[str] = []
    served: list[tuple[str, dict]] = []
    compat = {"on": True}

    def handler(tool):
        def run(args):
            called.append(tool)
            if tool == "credit.get_answer_pack" and compat["on"]:
                # BRIDGE (test harness only): hand the assistant score facts taken from the snapshot diff
                d = mcp.call(sub, "credit.get_snapshot_diff", CHAT_SCOPES, {})
                if not d.get("success"):
                    problems.append(f"credit.get_snapshot_diff: {d.get('error_code')} - {d.get('error')}")
                    raise RuntimeError(str(d.get("error_code")))
                r = d["result"]
                served.append(("credit.get_snapshot_diff", {k: r.get(k) for k in
                               ("bureau", "score", "previous_score", "score_change", "report_date", "previous_report_date")}))
                return {"matched": True, "bureau": r.get("bureau"), "report_date": r.get("report_date"),
                        "score": r.get("score"), "previous_score": r.get("previous_score")}
            out = mcp.call(sub, tool, CHAT_SCOPES, args)
            if not out.get("success"):
                problems.append(f"{tool}: {out.get('error_code')} - {out.get('error')}")
                raise RuntimeError(str(out.get("error_code")))
            served.append((tool, out["result"]))
            return out["result"]
        return run

    print(f"\n  Chat as {sub['subscriber_id']} ({plan.value} tier). The assistant's facts come from the MCP server. Blank line or q to leave.")
    print("  Bridge is ON: answer-pack requests are served from the snapshot diff, to work around a known mismatch "
          "between the concierge and MCP. Type /compat to switch it off and see the raw behaviour.")
    pending = first
    while True:
        if pending:
            q, pending = pending, None
            print(f"  you> {q}")
        else:
            q = input("  you> ").strip()
        if not q or q.lower() in {"q", "quit", "exit", "/back", "/exit"} or q.isdigit():
            return                                   # menu keys typed here leave the chat instead of being asked
        if q == "/compat":
            compat["on"] = not compat["on"]
            print(f"  bridge {'ON: answer-pack requests are served from the snapshot diff (harness only)' if compat['on'] else 'OFF: the assistant talks to MCP exactly as the code is written'}")
            continue
        problems.clear()
        called.clear()
        served.clear()
        start = len(mcp.events)
        try:
            if STATE["mode"] != "1":
                print("  (the model is working; on a CPU this can take a couple of minutes)", flush=True)
            writer = concierge.Concierge(dispatcher.concierge_client, fixtures={},
                                         handlers={t: handler(t) for t in CHAT_TOOLS})
            reply = writer.answer(concierge.TurnInput(question=q, summary="", plan=plan))
            result = concierge.combine_reply(reply, dispatcher.concierge_reviewer.review(concierge.review_view(reply)),
                                             mode="enforce")
            out = result.model_dump(mode="json")
            print("  assistant>", pretty(out))
            print(f"    tools the assistant called through MCP: {called}"
                  + (" (answer-pack requests served via credit.get_snapshot_diff by the bridge)" if compat["on"] and "credit.get_answer_pack" in called else ""))
            for tool_name, facts in served:
                print(f"    facts MCP served ({tool_name}): {json.dumps(facts, default=str)[:300]}")
            show_model()
            note("agent_runs")
            note("chat_turns")
        except Exception as e:                                # noqa: BLE001
            print(f"  assistant stopped: {type(e).__name__}: {str(e)[:300]}")
        for pr in problems:
            print("    tool problem:", pr)
        if any(pr.startswith("credit.get_answer_pack: invalid_input") for pr in problems):
            print("    FINDING: the concierge calls credit.get_answer_pack with no 'intent', but the MCP tool requires one,"
                  "\n             and MCP returns a prepared answer, while the concierge expects score facts. Type /compat to bridge it here.")
        show_audit(mcp, start)
        print()


def simple_event(label, agent_value, **kw):
    print(f"\n  {label}")
    try:
        if STATE["mode"] != "1":
            print("  (the model is working; this can take a couple of minutes on a CPU)", flush=True)
        print("  " + pretty(run_agent(agent_value, **kw)).replace("\n", "\n  "))
        show_model()
    except Exception as e:                                    # noqa: BLE001
        print(f"  stopped: {type(e).__name__}: {e}")


def behind_the_scenes():
    rows = [
        ("MCP server: OAuth, policy checks, audit hook", "mcp_audit_events", "audit events"),
        ("MCP subscriber directory (real Mongo data)", "mcp_reads", "reads"),
        ("MCP refusals (other subscriber, missing scope)", "mcp_refusals", "refusals"),
        ("Consent ledger (grant / withdraw)", "consent_changes", "changes"),
        ("Orchestrator + runner pipeline (vault, report cluster, snapshots)", "runner_runs", "runs"),
        ("Decision log in Mongo", "decision_rows", "rows seen"),
        ("Recommendations saved as drafts", "recommendations_saved", "saved"),
        ("Postgres audit log", "postgres_audit_rows", "new rows"),
        ("Concierge chat with facts served by MCP", "chat_turns", "turns"),
        ("Agent runs (any model mode)", "agent_runs", "runs"),
    ]
    print("\n  Components this session has actually exercised (from evidence):")
    for label, key, unit in rows:
        n = EVIDENCE.get(key, 0)
        print(f"    {'YES' if n else ' - '}  {label}" + (f"  [{n} {unit}]" if n else ""))
    usage_new()
    print(f"\n  Models (mode: {MODE_NAMES[STATE['mode']]}{', local model SIMULATED DOWN' if STATE['dead'] else ''}):")
    if STATE["mode"] == "1" and not MODEL_STATS:
        print("    no model calls: the agents used their template wording")
    else:
        m = MODEL_STATS
        print(f"    calls {m.get('calls', 0)}: local {m.get('local', 0)}, external {m.get('external', 0)}, "
              f"unavailable {m.get('unavailable', 0)}; escalated {m.get('escalated', 0)}, failed {m.get('failed', 0)}; "
              f"tokens in/out {m.get('tokens_in', 0)}/{m.get('tokens_out', 0)}")


# ---- main ------------------------------------------------------------------------
def pick_subscriber(db):
    subs = db[os.environ.get("SUBSCRIBERS_COLLECTION", "subscribers")]
    seeded = list(subs.find({"_test_seeded": True}).sort("subscriber_id", 1))
    if not seeded:
        sys.exit("No seeded demo subscribers found.")
    print("\nDemo subscribers:")
    for i, s in enumerate(seeded, 1):
        print(f"  {i:>2}. {s['subscriber_id']}  plan={s.get('plan')}  status={s.get('subscription_status')}/"
              f"{s.get('payment_status')}  case={s.get('sim_case')}")
    while True:
        pick = input("Who are you today? (number) ").strip()
        if pick.isdigit() and 1 <= int(pick) <= len(seeded):
            return seeded[int(pick) - 1], seeded
        print("Not a valid number.")


def main():
    print("CreditCliq: be a subscriber")
    try:
        db = connect()
    except Exception as e:                                    # noqa: BLE001
        sys.exit(f"MongoDB unreachable ({type(e).__name__}). Check your network or DNS first (python e2e\\preflight.py).")
    USAGE_FILE.write_text("", encoding="utf-8")
    choose_model(initial=True)
    if STATE["dispatcher"] is None:
        set_mode("1")
    sub, seeded = pick_subscriber(db)
    other = next(s for s in seeded if s["subscriber_id"] != sub["subscriber_id"])
    mcp = start_mcp(db)
    consented: set[str] = set()

    def give(s):
        mcp.consent(s["subscriber_id"], True)
        consented.add(s["subscriber_id"])
        print(f"  Consent recorded for {s['subscriber_id']} (scopes: {', '.join(mcp.consent_scopes) or 'none needed'}).")

    give(sub)
    while True:
        print(f"\nYou are {sub['subscriber_id']} ({sub.get('plan')}, {sub.get('subscription_status')}). What happens next?")
        print("  1. Open the app: my plan and billing cycle        (MCP + real subscriber data)")
        print("  2. Someone tries to see another person's data     (MCP security)")
        print("  3. It is my month-end: run my credit review       (orchestrator, vault, reports, model, decision log)")
        print("  4. I chat with the assistant                      (concierge, facts via MCP from real data)")
        print("  5. My repayment failed                            (repayment coach, sample facts)")
        print("  6. A new account shows up on my credit report     (identity guardian, sample facts)")
        print("  7. Behind the scenes: what has been exercised so far")
        print("  8. Switch subscriber")
        print(f"  9. I {'WITHDRAW' if sub['subscriber_id'] in consented else 'GIVE'} my consent to use my credit data"
              f"   (consent is {'ON' if sub['subscriber_id'] in consented else 'OFF'})")
        print("  i. Show me an insight on my income and spending   (income insight, sample facts)")
        print(f"  m. Change the model (now: {MODE_NAMES[STATE['mode']]}{', local model SIMULATED DOWN' if STATE['dead'] else ''})")
        print("  r. See what the system has recorded (Postgres + Mongo)")
        print("  q. Quit")
        raw = input("> ").strip()
        c = raw.lower()
        try:
            if c == "1":
                my_account(mcp, sub)
            elif c == "2":
                forbidden(mcp, sub, other)
            elif c == "3":
                monthly_review(db, sub)
            elif c == "4":
                mcp_chat(mcp, sub)
            elif c == "5":
                simple_event("Repayment failed:", "repayment_coach", repayment_event="failed")
            elif c == "6":
                simple_event("New account alert:", "identity_guardian")
            elif c == "7":
                behind_the_scenes()
            elif c == "8":
                sub, seeded = pick_subscriber(db)
                other = next(s for s in seeded if s["subscriber_id"] != sub["subscriber_id"])
                if sub["subscriber_id"] not in consented:
                    give(sub)
            elif c == "9":
                sid = sub["subscriber_id"]
                if sid in consented:
                    mcp.consent(sid, False)
                    consented.discard(sid)
                    print("  Consent withdrawn. Try the chat again: stored credit facts should now be refused.")
                else:
                    give(sub)
            elif c == "i":
                simple_event("Income insight:", "income_insight")
            elif c == "m":
                choose_model()
            elif c == "r":
                p = subprocess.run([sys.executable, str(HERE / "records.py")], cwd=ROOT, capture_output=True,
                                   encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1"))
                print("\n" + p.stdout + (p.stderr[-600:] if p.stderr.strip() else ""))
            elif c == "q":
                behind_the_scenes()
                return
            elif len(raw) > 3:
                mcp_chat(mcp, sub, first=raw)            # a sentence typed at the menu starts the chat with it
            else:
                print("  Pick a number or letter from the menu, or just type a question for the assistant.")
        except (KeyboardInterrupt, EOFError):
            raise
        except Exception as e:                                # noqa: BLE001
            print(f"\n  That step stopped with {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nbye")