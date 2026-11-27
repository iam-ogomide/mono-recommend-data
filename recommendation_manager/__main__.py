"""Restricted local-only development CLI for draft review."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from audit_logs import AuditLog, AuditUnavailable, PostgresAuditStore
from .manager import RecommendationManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Review local development drafts; does not deliver messages.")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--status", choices=("draft", "approved", "discarded"), default="draft")
    showing = sub.add_parser("show")
    showing.add_argument("draft_id")
    for action in ("edit", "approve", "discard"):
        command = sub.add_parser(action)
        command.add_argument("draft_id")
        command.add_argument("--actor", required=True, help="Pseudonymous operator code; not authenticated")
        command.add_argument("--revision", required=True, type=int)
        if action == "edit":
            command.add_argument("--message-file", required=True, type=Path)
    args = parser.parse_args()
    load_dotenv()
    if os.getenv("RECOMMENDATION_MANAGER_LOCAL_ADMIN") != "1":
        parser.error("Set RECOMMENDATION_MANAGER_LOCAL_ADMIN=1 for the unauthenticated local development CLI.")
    dsn, audit_dsn = os.getenv("ORCHESTRATOR_DATABASE_URL"), os.getenv("AUDIT_DATABASE_URL")
    if not dsn or not audit_dsn:
        parser.error("Set ORCHESTRATOR_DATABASE_URL and AUDIT_DATABASE_URL.")
    manager = RecommendationManager(
        lambda: psycopg.connect(dsn),
        AuditLog(PostgresAuditStore(lambda: psycopg.connect(audit_dsn))),
    )
    try:
        if args.command == "list":
            print(json.dumps(manager.list_drafts(args.status), indent=2, default=str))
        elif args.command == "show":
            print(json.dumps(manager.get(args.draft_id), indent=2, default=str))
        else:
            message = json.loads(args.message_file.read_text(encoding="utf-8")) if args.command == "edit" else None
            manager.decide(args.draft_id, args.actor, args.command, expected_revision=args.revision, message=message)
            print("Decision recorded. No recommendation was published or delivered.")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Could not review draft: {exc}\n")
    except (psycopg.Error, AuditUnavailable):
        parser.exit(1, "Could not review draft: database or audit log unavailable.\n")


if __name__ == "__main__":
    main()
