r"""Prints the SHAPE of one report document and one subscriber document: field paths and types only.
No values are ever printed, so it is safe to paste the output here.

    python e2e\shape.py
"""
import os
from pathlib import Path

from pymongo import MongoClient

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def walk(v, p=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from walk(x, f"{p}.{k}" if p else k)
    elif isinstance(v, list):
        yield (p + "[]", f"list({len(v)})")
        if v:
            yield from walk(v[0], p + "[]")
    else:
        yield p, type(v).__name__


def show(title, doc, limit=90):
    print(f"\n=== {title} ===")
    if not doc:
        print("NO DOCUMENTS")
        return
    seen = set()
    for path, typ in walk(doc):
        if path not in seen and len(seen) < limit:
            seen.add(path)
            print(f"  {path}: {typ}")


def client(uri_env, db_env):
    uri = os.environ.get(uri_env) or os.environ["MONGO_URI"]
    name = os.environ.get(db_env) or os.environ["MONGO_DB"]
    return MongoClient(uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=5000)[name]


report_db = client("REPORT_MONGO_URI", "REPORT_MONGO_DB")
col = os.environ["REPORT_SOURCE_COLLECTION"]
print(f"report collection '{col}': {report_db[col].estimated_document_count()} docs")
show("one report document (shape only)", report_db[col].find_one({}, sort=[("pulled_at", -1)]))

main_db = client("MONGO_URI", "MONGO_DB")
subs = main_db[os.environ.get("SUBSCRIBERS_COLLECTION", "subscribers")]
sub_id = os.environ.get("E2E_SUBSCRIBER", "SUB-0001")
show(f"subscriber {sub_id} (shape only)", subs.find_one({"subscriber_id": sub_id}) or subs.find_one())