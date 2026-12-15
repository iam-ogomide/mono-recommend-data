r"""One command that tells you what is ready for a LIVE test and what is not.

    python e2e\preflight.py

Reads the same environment as runner.py (.env is loaded if python-dotenv is installed).
Optional settings it will also check when present:
    E2E_SUBSCRIBER   a real subscriber id from your dev Mongo
    E2E_MCP_URL      where your MCP server is running      (default http://127.0.0.1:8000)
    E2E_LLM_URL      base URL of your local LLM gateway / llama-server
    NATS_URL         e.g. nats://127.0.0.1:4222
Secret values are never printed; only whether they are set.
"""
from __future__ import annotations

import os
import socket
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

results: list[tuple[str, str, str]] = []


def check(name, fn):
    try:
        out = fn()
        if out is None:
            return
        results.append((name, "OK", str(out)))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:                 # noqa: BLE001  (DNS and driver errors included)
        results.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:140]}"))


def env_set(*names):
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise RuntimeError("not set: " + ", ".join(missing))
    return "all set"


def http(url, timeout=4):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status


_db = {}


def mongo():
    if "err" in _db:                           # fail fast after the first failure
        raise RuntimeError(_db["err"])
    if "db" not in _db:
        try:
            from pymongo import MongoClient
            c = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=5000,
                            connectTimeoutMS=5000, tz_aware=True)
            c.admin.command("ping")
            _db["db"] = c[os.environ["MONGO_DB"]]
        except BaseException as e:             # noqa: BLE001
            _db["err"] = f"{type(e).__name__}: {str(e)[:120]}"
            raise
    return _db["db"]


def subscriber_found():
    sub = os.environ.get("E2E_SUBSCRIBER")
    if not sub:
        results.append(("test subscriber", "SKIP", "E2E_SUBSCRIBER not set"))
        return None
    col = mongo()[os.environ.get("SUBSCRIBERS_COLLECTION", "subscribers")]
    for f in ("subscriber_id", "_id", "id", "subscriberId"):
        if col.find_one({f: sub}):
            return f"{sub} found (matched on '{f}')"
    sample = col.find_one() or {}
    raise RuntimeError(f"{sub} not found; subscriber docs have fields {sorted(sample)}")


def collection_count(env_name, default, prefix=None):
    name = os.environ.get(env_name, default)
    if not name:
        raise RuntimeError(f"{env_name} not set")
    db, where = mongo(), "main DB"
    if prefix and os.environ.get(prefix + "_MONGO_URI"):          # runner reads reports from here
        from pymongo import MongoClient
        c = MongoClient(os.environ[prefix + "_MONGO_URI"], serverSelectionTimeoutMS=5000,
                        connectTimeoutMS=5000, tz_aware=True)
        db = c[os.environ.get(prefix + "_MONGO_DB") or os.environ["MONGO_DB"]]
        where = f"{prefix.lower()} cluster"
    return f"{name}: {db[name].estimated_document_count()} docs ({where})"


def audit_db():
    import psycopg
    with psycopg.connect(os.environ["AUDIT_DATABASE_URL"], connect_timeout=5) as conn:
        tables = [r[0] for r in conn.execute(
            "select table_name from information_schema.tables where table_schema='public'")]
    audit = [t for t in tables if "audit" in t]
    if not audit:
        raise RuntimeError("connected, but no audit table (apply audit_logs/audit_schema.sql)")
    return "tables: " + ", ".join(audit)


def mcp():
    base = os.environ.get("E2E_MCP_URL")
    if not base:
        results.append(("MCP server", "SKIP", "no standalone server configured; the tests run the MCP app in-process "
                                              "(set E2E_MCP_URL to check a running one)"))
        return None
    base = base.rstrip("/")
    info = http(base + "/mcp/info")
    try:
        ready = http(base + "/mcp/ready")
    except Exception as e:                     # noqa: BLE001
        return f"{base} answers /mcp/info ({info}) but /mcp/ready failed: {e}"
    return f"{base} info={info} ready={ready}"


def local_llm():
    base = os.environ.get("E2E_LLM_URL") or "http://127.0.0.1:8080"      # the gateway's own default
    for path in ("/health", "/v1/models", "/"):
        try:
            return f"{base} {path} -> {http(base.rstrip('/') + path)}"
        except Exception:                      # noqa: BLE001
            continue
    raise RuntimeError(f"{base} did not answer")


def nats():
    url = os.environ.get("NATS_URL")
    if not url:
        results.append(("NATS", "SKIP", "NATS_URL not set"))
        return None
    u = urlparse(url)
    socket.create_connection((u.hostname, u.port or 4222), timeout=4).close()
    return f"{u.hostname}:{u.port or 4222} accepts connections"


check("runner settings", lambda: env_set("MONGO_URI", "MONGO_DB", "REPORT_SOURCE_COLLECTION"))
check("vault keys", lambda: env_set("VAULT_KEKS", "VAULT_KEK_CURRENT", "VAULT_LOOKUP_KEY"))
check("audit DB setting", lambda: env_set("AUDIT_DATABASE_URL"))
check("MongoDB reachable", lambda: (mongo(), "ping ok")[1])
check("test subscriber", subscriber_found)
check("report source", lambda: collection_count("REPORT_SOURCE_COLLECTION", "", "REPORT"))
check("vault collection", lambda: collection_count("VAULT_TOKENS_COLLECTION", "runner_vault_tokens"))
check("Postgres audit log", audit_db)
def table_exists(url_env, table, hint):
    url = os.environ.get(url_env)
    if not url:
        raise RuntimeError(f"{url_env} not set")
    import psycopg
    with psycopg.connect(url, connect_timeout=5) as conn:
        found = conn.execute("select 1 from information_schema.tables where table_name = %s", (table,)).fetchone()
    if not found:
        raise RuntimeError(f"connected, but table '{table}' does not exist ({hint})")
    return f"table {table} present"


check("MCP consent ledger", lambda: table_exists("CONSENT_DATABASE_URL", "consent_events", "apply consent_ledger.sql"))
check("MCP audit table", lambda: table_exists("AUDIT_DATABASE_URL", os.environ.get("MCP_AUDIT_TABLE", "mcp_audit_events"),
                                              "see policy.audit_schema_sql()"))
check("MCP server", mcp)
check("local LLM", local_llm)
check("Gemini settings", lambda: env_set("GEMINI_API_KEY", "GEMINI_MODEL"))
check("NATS", nats)

width = max(len(n) for n, _, _ in results)
for name, status, detail in results:
    print(f"{status:<5} {name:<{width}}  {detail}")
bad = [n for n, s, _ in results if s == "FAIL"]
print(f"\n{len(bad)} not ready: {', '.join(bad)}" if bad else "\nAll checked services are ready.")
sys.exit(1 if bad else 0)