"""PostgreSQL decisions for the explicitly scoped existing-data gateway test."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from runner import DecisionRow


class PostgresDecisionLog:
    def __init__(self, connect: Callable[[], Any], tokens: Mapping[str, str]) -> None:
        self._connect = connect
        self._tokens = tokens

    def write(self, row: DecisionRow) -> None:
        token = self._tokens.get(row.subscriber_id)
        if token is None:
            raise ValueError("DECISION_SUBSCRIBER_TOKEN_UNAVAILABLE")
        decision = row.model_dump(mode="json", exclude={"subscriber_id"})
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO orchestrator_decision_log (run_id, subscriber_token, decision)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (run_id, subscriber_token)
                DO UPDATE SET decision = EXCLUDED.decision
                """,
                (row.run_id, token, json.dumps(decision)),
            )
