"""Local, synthetic-only Concierge chat API."""
from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import psycopg
import redis
from dotenv import load_dotenv
from pymongo import MongoClient

from orchestrator.agent_workflow import AgentWorkflowDispatcher
from orchestrator.chat import ChatInputError, ChatRunFailed, EncryptedChatHistory, SessionNotFound, SyntheticConciergeChat
from orchestrator.run_worker import _local_gateway_runtime
from orchestrator.store import PostgresOrchestratorStore
from orchestrator.subscriber_adapters import sample_subscriber_adapters

logger = logging.getLogger(__name__)
MAX_BODY = 8192


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} before starting synthetic chat.")
    return value


def build_chat() -> tuple[SyntheticConciergeChat, MongoClient, redis.Redis]:
    if os.environ.get("ORCHESTRATOR_SYNTHETIC_DATA") != "1" or os.environ.get("CHAT_SYNTHETIC_MODE") != "1":
        raise RuntimeError("Synthetic chat requires CHAT_SYNTHETIC_MODE=1 and ORCHESTRATOR_SYNTHETIC_DATA=1.")
    dsn = _required("ORCHESTRATOR_TEST_DATABASE_URL")
    if dsn == os.environ.get("ORCHESTRATOR_DATABASE_URL"):
        raise ValueError("Synthetic chat requires a separate PostgreSQL test database.")
    mongo_db = _required("CHAT_TEST_MONGO_DB")
    if mongo_db == os.environ.get("MONGO_DB"):
        raise ValueError("Synthetic chat requires a separate MongoDB test database.")
    try:
        encoded = _required("CHAT_ENCRYPTION_KEY")
        key = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("CHAT_ENCRYPTION_KEY must be a URL-safe base64 encoded 32-byte key.") from None
    if len(key) != 32:
        raise ValueError("CHAT_ENCRYPTION_KEY must be a URL-safe base64 encoded 32-byte key.")
    mongo = MongoClient(_required("CHAT_TEST_MONGO_URI"), serverSelectionTimeoutMS=5000)
    cache = redis.Redis.from_url(_required("CHAT_TEST_REDIS_URL"), socket_connect_timeout=5)
    try:
        mongo.admin.command("ping")
        cache.ping()
        with psycopg.connect(dsn, connect_timeout=5) as conn:
            row = conn.execute(
                "SELECT to_regclass('orchestrator_runs'), to_regclass('orchestrator_subscriber_runs'), "
                "to_regclass('orchestrator_checkpoints'), to_regclass('orchestrator_stop_switches')"
            ).fetchone()
            if not row or not all(row):
                raise RuntimeError("Apply orchestrator/schema.sql to the test PostgreSQL database.")
        observability = None
        if os.environ.get("ORCHESTRATOR_AGENT_COST_TRACKING") == "1":
            from cost_tracker.model_usage import PostgresModelUsage
            from orchestrator.observability import WorkflowObservability

            observability = WorkflowObservability(None, PostgresModelUsage(lambda: psycopg.connect(dsn)))
            logger.warning("Synthetic chat model metering is best-effort; costs are estimates.")
        gateway = _local_gateway_runtime(
            observability, measure_cpu=observability is not None, allow_synthetic_gemini=True
        )
        chat = SyntheticConciergeChat(
            PostgresOrchestratorStore(lambda: psycopg.connect(dsn)),
            AgentWorkflowDispatcher(gateway.client),
            sample_subscriber_adapters(),
            EncryptedChatHistory(mongo[mongo_db]["synthetic_concierge_sessions"], cache, key),
            observability=observability,
        )
    except Exception:
        mongo.close()
        cache.close()
        raise
    return chat, mongo, cache


class ChatServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], chat: SyntheticConciergeChat, api_key: str) -> None:
        if len(api_key) < 32:
            raise ValueError("CHAT_API_KEY must be at least 32 characters.")
        if address[0] != "127.0.0.1":
            raise ValueError("Synthetic chat may only listen on 127.0.0.1.")
        self.chat, self.api_key = chat, api_key
        super().__init__(address, ChatHandler)


class ChatHandler(BaseHTTPRequestHandler):
    server: ChatServer

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _send(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        provided = self.headers.get("Authorization", "")
        if not hmac.compare_digest(provided.encode("utf-8"), f"Bearer {self.server.api_key}".encode("utf-8")):
            self._send(401, {"error": "UNAUTHORIZED"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send(400, {"error": "INVALID_BODY"})
            return
        if length < 0 or length > MAX_BODY:
            self._send(413, {"error": "BODY_TOO_LARGE"})
            return
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send(400, {"error": "INVALID_BODY"})
            return
        if not isinstance(data, dict):
            self._send(400, {"error": "INVALID_BODY"})
            return
        try:
            if self.path == "/v1/sessions" and not data:
                self._send(201, {"session_id": self.server.chat.create_session()})
                return
            parts = self.path.split("/")
            if len(parts) == 5 and parts[1:3] == ["v1", "sessions"] and parts[4] == "turn":
                if set(data) != {"question"}:
                    self._send(400, {"error": "INVALID_BODY"})
                    return
                self._send(200, self.server.chat.turn(parts[3], data["question"]))
                return
            self._send(404, {"error": "NOT_FOUND"})
        except ChatInputError as exc:
            self._send(400, {"error": str(exc)})
        except SessionNotFound:
            self._send(404, {"error": "SESSION_NOT_FOUND"})
        except (ChatRunFailed, RuntimeError) as exc:
            logger.error("Synthetic chat run failed: error=%s", type(exc).__name__)
            self._send(503, {"error": "CHAT_RUN_FAILED"})
        except Exception as exc:
            logger.error("Synthetic chat request failed: error=%s", type(exc).__name__)
            self._send(500, {"error": "CHAT_REQUEST_FAILED"})


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    api_key = _required("CHAT_API_KEY")
    if len(api_key) < 32:
        raise ValueError("CHAT_API_KEY must be at least 32 characters.")
    port = int(os.environ.get("CHAT_PORT", "8091"))
    chat, mongo, cache = build_chat()
    try:
        with ChatServer(("127.0.0.1", port), chat, api_key) as server:
            logger.info("Synthetic Concierge chat API ready on 127.0.0.1:%s", port)
            server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Synthetic Concierge chat API stopped")
    finally:
        mongo.close()
        cache.close()


if __name__ == "__main__":
    main()
