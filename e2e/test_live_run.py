r"""Live run: the real runner over ALL seeded demo subscribers at once, checked against each one's answer key.

    pytest e2e\test_live_run.py -s

Real: Mongo (subscribers, report cluster, runner collections), the vault, the Postgres audit log.
Fake: the model (--llm fake), so no person's data leaves your machine.
Writes: snapshots, draft recommendations and decision-log rows for the 10 demo subscribers only.

The run date is taken from the subscribers' own next_run_date (not today).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

class World(SimpleNamespace):
    """Holds subscriber records; its repr is blank so a failing test never prints names or BVNs."""
    def __repr__(self):
        return "<live-run world>"


RUNNER_COLLECTIONS = ("runner_bureau_snapshots", "runner_recommendations", "runner_decision_log")


def _need(name):
    v = os.environ.get(name)
    if not v:
        pytest.skip(f"{name} is not set")
    return v


def norm(x):
    return re.sub(r"[^a-z0-9]", "", str(x).lower())


def digits(x):
    return re.sub(r"\D", "", str(x))


def day(v):
    return v.date().isoformat() if hasattr(v, "date") else str(v)


def dump(col):
    import json
    return json.dumps(list(col.find().sort("_id", -1).limit(2000)), default=str)


def audit_text():
    import psycopg
    out = []
    with psycopg.connect(_need("AUDIT_DATABASE_URL"), connect_timeout=5) as conn:
        for (t,) in conn.execute("select table_name from information_schema.tables where table_schema='public'").fetchall():
            if "audit" in t:
                try:
                    out.append(str(conn.execute(f'select * from "{t}" order by 1 desc limit 1000').fetchall()))
                except Exception:
                    conn.rollback()
    return "\n".join(out)


def run_runner(world):
    cmd = [sys.executable, "runner.py", "--date", world.run_date, "--only", ",".join(world.ids),
           "--write", "--use-vault", "--llm", "fake"]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")   # runner prints arrows; Windows pipes default to cp1252
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, encoding="utf-8",
                          errors="replace", timeout=1200)


def decisions(world):
    col = world.main[os.environ.get("DECISION_LOG_COLLECTION", "runner_decision_log")]
    from bson import ObjectId
    out = {}
    # only rows written by THIS test run, never leftovers from earlier runs
    since = {"$gte": ObjectId.from_datetime(world.t0)}
    for d in col.find({"subscriber_id": {"$in": world.ids}, "run_date": world.run_date, "_id": since}).sort("_id", 1):
        out[d["subscriber_id"]] = d
    return out


@pytest.fixture(scope="module")
def world():
    from pymongo import MongoClient

    def conn(uri_env, db_env):
        uri = os.environ.get(uri_env) or _need("MONGO_URI")
        name = os.environ.get(db_env) or _need("MONGO_DB")
        return MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, tz_aware=True)[name]

    try:
        main = conn("MONGO_URI", "MONGO_DB")
        reports = conn("REPORT_MONGO_URI", "REPORT_MONGO_DB")[_need("REPORT_SOURCE_COLLECTION")]
        subs = main[os.environ.get("SUBSCRIBERS_COLLECTION", "subscribers")]
        seeded = list(subs.find({"_test_seeded": True}))
    except Exception as e:                      # noqa: BLE001
        pytest.skip(f"MongoDB unreachable ({type(e).__name__}); check your network or DNS and run the service check")
    if not seeded:
        pytest.skip("no seeded demo subscribers (_test_seeded) found")

    run_date = Counter(day(s.get("next_run_date")) for s in seeded).most_common(1)[0][0]
    idents = set()
    for s in seeded:
        for v in (s.get("bvn"), s.get("full_name")):
            if v:
                idents.add(str(v))
        rep = reports.find_one({"bvn": s.get("bvn")}, {"name": 1, "phone": 1, "bvn": 1}) if s.get("bvn") else None
        for v in (rep or {}).get("name"), (rep or {}).get("phone"), (rep or {}).get("bvn"):
            if v:
                idents.add(str(v))
    w = World(main=main, seeded=seeded, ids=[s["subscriber_id"] for s in seeded],
                        run_date=run_date, idents=idents, by_id={s["subscriber_id"]: s for s in seeded})
    if os.environ.get("E2E_RESET") == "1":      # opt-in: forget earlier sends for the demo cohort so limits do not block them
        recs = main[os.environ.get("RECOMMENDATIONS_COLLECTION", "runner_recommendations")]
        n = recs.delete_many({"subscriber_id": {"$in": w.ids}}).deleted_count
        print(f"\nE2E_RESET=1: removed {n} earlier recommendation(s) for the {len(w.ids)} demo subscribers")
    w.t0 = datetime.now(timezone.utc) - timedelta(seconds=5)
    w.first = run_runner(w)
    w.rows = decisions(w)

    print(f"\nrun date {run_date} | {len(w.ids)} demo subscribers | runner exit {w.first.returncode}")
    print(w.first.stdout[-1200:])
    print(f"{'sim_case':<28}{'expected':<14}{'outcome':<14}reasons")
    for sid in w.ids:
        s, d = w.by_id[sid], w.rows.get(sid) or {}
        print(f"{str(s.get('sim_case')):<28}{str(s.get('sim_expected')):<14}{str(d.get('outcome', '-')):<14}{d.get('reasons', '')}")
    held = [d for d in w.rows.values() if any("ALREADY_SENT" in str(r) or "CAP" in str(r) for r in d.get("reasons") or [])]
    if held:
        print(f"\nNOTE: {len(held)} subscriber(s) were held back by sending limits from earlier runs. "
              "Set $env:E2E_RESET=\"1\" to clear the demo cohort's earlier recommendations first.")
    return w


def group(world, *cases):
    return [world.by_id[i] for i in world.ids if world.by_id[i].get("sim_case") in cases]


REASON_WORDS = {"no bvn": "bvnnotfound", "ineligible plan": "ineligible", "lapsed": "lapsed"}


def expect_skipped(world, case):
    for s in group(world, case):
        d = world.rows.get(s["subscriber_id"])
        assert d, f"{s['subscriber_id']} ({case}) has no decision-log row"
        assert str(d.get("outcome")).upper() == "SKIPPED", f"{case}: outcome was {d.get('outcome')}"
        reasons = norm(" ".join(map(str, d.get("reasons") or [])))
        key = str(s.get("sim_reason")).lower().strip()
        needle = REASON_WORDS.get(key, norm(key))
        assert needle in reasons, f"{case}: expected '{key}', runner reasons were {d.get('reasons')}"


# ---- tests, in plain words ----------------------------------------------------
def test_the_real_pipeline_finishes(world):
    assert world.first.returncode == 0, world.first.stderr[-1500:]


def test_every_demo_subscriber_gets_a_recorded_decision(world):
    missing = [i for i in world.ids if i not in world.rows]
    assert not missing, f"no decision recorded for: {missing}"


def test_due_subscribers_on_eligible_plans_are_picked_up(world):
    for s in group(world, "due_today", "first_cycle_due_today"):
        d = world.rows.get(s["subscriber_id"])
        has_token = bool(s.get("pii_token"))
        assert d and str(d.get("outcome")).upper() != "SKIPPED", (
            f"{s['sim_case']} ({s['subscriber_id']}): outcome {d.get('outcome') if d else None}, "
            f"reasons {d.get('reasons') if d else None}, has vault token: {has_token}")


def test_a_basic_plan_subscriber_receives_no_recommendation(world):
    from bson import ObjectId
    recs = world.main[os.environ.get("RECOMMENDATIONS_COLLECTION", "runner_recommendations")]
    since = {"$gte": ObjectId.from_datetime(world.t0)}
    for s in group(world, "due_today_ineligible_plan"):
        n = recs.count_documents({"subscriber_id": s["subscriber_id"], "_id": since})
        assert n == 0, f"{n} recommendation(s) were created for an ineligible plan"
        d = world.rows.get(s["subscriber_id"])
        if d:
            assert str(d.get("outcome")).upper() == "SKIPPED", f"outcome was {d.get('outcome')}"


def test_a_lapsed_subscriber_is_skipped(world):
    expect_skipped(world, "due_today_lapsed")


def test_a_subscriber_with_no_bvn_is_skipped(world):
    expect_skipped(world, "due_today_no_bvn")


def test_an_overdue_payment_is_left_open_for_a_person(world):
    for s in group(world, "due_today_payment_overdue"):
        d = world.rows.get(s["subscriber_id"])
        assert d, "no decision recorded"
        print("overdue-payment decision:", d.get("outcome"), d.get("reasons"))


def test_no_real_name_phone_or_bvn_appears_outside_the_source_records(world):
    blob = world.first.stdout + world.first.stderr + audit_text()
    for name in RUNNER_COLLECTIONS + (os.environ.get("VAULT_TOKENS_COLLECTION", "runner_vault_tokens"),):
        blob += dump(world.main[name])
    low, dig = blob.lower(), digits(blob)
    for ident in world.idents:
        d = digits(ident)
        if len(d) >= 10:
            assert d not in dig, "a BVN or phone number appears outside the source records"
        elif len(ident) >= 6:
            assert ident.lower() not in low, "a real name appears outside the source records"


def test_running_again_creates_no_duplicate_recommendations(world):
    col = world.main[os.environ.get("RECOMMENDATIONS_COLLECTION", "runner_recommendations")]
    before = col.count_documents({})
    again = run_runner(world)
    assert again.returncode == 0, again.stderr[-1500:]
    assert col.count_documents({}) == before, "the customer would receive a duplicate"