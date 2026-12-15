r"""What has the system actually recorded? Postgres tables and Mongo collections: counts, newest write,
column names and tallies of category columns. It never prints personal values.

    python e2e\records.py
"""
from __future__ import annotations

import os
import re
from collections import OrderedDict
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

SAFE_CATEGORY = re.compile(r"(event|action|type|outcome|status|decision|tool|purpose|kind|state|trigger|bureau|route|tier|model)", re.I)


def section(title):
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------- Postgres
def postgres():
    import psycopg
    from psycopg import sql

    groups: "OrderedDict[str, list[str]]" = OrderedDict()
    for k, v in sorted(os.environ.items()):
        if v and (k.endswith("DATABASE_URL") or k in ("DATABASE_URL", "PG_DSN", "POSTGRES_URL")):
            groups.setdefault(v, []).append(k)
    if not groups:
        section("Postgres")
        print("  no *_DATABASE_URL settings found")
        return
    for dsn, names in groups.items():
        section("Postgres  (" + ", ".join(names) + ")")
        try:
            conn = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
        except Exception as e:                                  # noqa: BLE001
            print(f"  cannot connect: {type(e).__name__}")
            continue
        with conn:
            tables = conn.execute(
                "select table_schema, table_name from information_schema.tables "
                "where table_type='BASE TABLE' and table_schema not in ('pg_catalog','information_schema') "
                "order by 1,2").fetchall()
            if not tables:
                print("  connected, but no tables")
            for schema, table in tables:
                ident = sql.Identifier(schema, table)
                try:
                    n = conn.execute(sql.SQL("select count(*) from {}").format(ident)).fetchone()[0]
                    cols = conn.execute(
                        "select column_name, data_type from information_schema.columns "
                        "where table_schema=%s and table_name=%s order by ordinal_position", (schema, table)).fetchall()
                    line = f"  {table}: {n} row(s)"
                    ts = next((c for c, t in cols if t.startswith("timestamp")), None)
                    if ts and n:
                        newest = conn.execute(sql.SQL("select max({}) from {}").format(sql.Identifier(ts), ident)).fetchone()[0]
                        line += f", newest {ts} = {newest}"
                    print(line)
                    print("     columns:", ", ".join(c for c, _ in cols)[:240])
                    for c, t in cols:
                        if n and t in ("text", "character varying", "USER-DEFINED", "jsonb") and SAFE_CATEGORY.search(c) and t != "jsonb":
                            rows = conn.execute(sql.SQL("select {c}, count(*) from {t} group by 1 order by 2 desc limit 8")
                                                .format(c=sql.Identifier(c), t=ident)).fetchall()
                            if rows and len(rows) <= 8 and all(r[0] is None or len(str(r[0])) <= 40 for r in rows):
                                print(f"     {c}: " + ", ".join(f"{r[0]}={r[1]}" for r in rows))
                except Exception as e:                           # noqa: BLE001
                    print(f"  {table}: could not read ({type(e).__name__})")


# ---------------------------------------------------------------- Mongo
def newest(col):
    d = col.find_one({}, {"_id": 1}, sort=[("_id", -1)])
    try:
        return d["_id"].generation_time.isoformat(timespec="seconds") if d else None
    except Exception:                                            # noqa: BLE001
        return None


def tally(col, field, limit=8):
    try:
        rows = list(col.aggregate([{"$group": {"_id": f"${field}", "n": {"$sum": 1}}}, {"$sort": {"n": -1}}, {"$limit": limit}]))
    except Exception:                                            # noqa: BLE001
        return None
    if not rows or all(r["_id"] is None for r in rows):
        return None
    if any(isinstance(r["_id"], (dict, list)) or len(str(r["_id"])) > 40 for r in rows):
        return None
    return ", ".join(f"{r['_id']}={r['n']}" for r in rows)


def mongo():
    from pymongo import MongoClient
    section("MongoDB (main database)")
    try:
        db = MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=5000, connectTimeoutMS=5000, tz_aware=True)[os.environ["MONGO_DB"]]
        names = sorted(db.list_collection_names())
    except Exception as e:                                       # noqa: BLE001
        print(f"  cannot connect: {type(e).__name__}")
        return
    for name in names:
        col = db[name]
        line = f"  {name}: {col.estimated_document_count()} doc(s)"
        if name.startswith("runner_") or name.startswith("e2e_"):
            when = newest(col)
            if when:
                line += f", newest write {when}"
        print(line)
    tallies = {
        "runner_decision_log": ("outcome", "bureau"),
        "runner_recommendations": ("state", "trigger", "trigger_code", "status"),
        "runner_bureau_snapshots": ("bureau",),
    }
    for name, fields in tallies.items():
        if name in names:
            for f in fields:
                t = tally(db[name], f)
                if t:
                    print(f"     {name}.{f}: {t}")


if __name__ == "__main__":
    for step in (postgres, mongo):
        try:
            step()
        except Exception as e:                                   
            print(f"\n{step.__name__} failed: {type(e).__name__}: {str(e)[:200]}")