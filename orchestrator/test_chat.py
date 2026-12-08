import json
import threading
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import redis

from agents.concierge.agent import GOLDEN
from agents.recommendation.agent import ScriptedLLM
from cost_tracker.model_usage import PostgresModelUsage
from model_gateway.gateway import ModelGateway
from orchestrator import chat_api
from orchestrator.agent_workflow import AgentWorkflowDispatcher
from orchestrator.chat import (
    ChatInputError, ChatRunFailed, EncryptedChatHistory, SAFE_HANDOFF,
    SessionNotFound, SyntheticConciergeChat,
)
from orchestrator.chat_api import ChatServer
from orchestrator.chat_cli import _post
from orchestrator.store import InMemoryOrchestratorStore
from orchestrator.subscriber_adapters import SYNTHETIC_SUBSCRIBER_TOKEN, sample_subscriber_adapters
from orchestrator.observability import WorkflowObservability


class FakeCollection:
    def __init__(self):
        self.docs = {}

    def insert_one(self, doc):
        self.docs[doc["_id"]] = deepcopy(doc)

    def find_one(self, query, projection):
        doc = self.docs.get(query["_id"])
        if doc is None:
            return None
        result = {"version": doc["version"]}
        if "turns" in projection:
            result["turns"] = doc["turns"][-4:]
        return deepcopy(result)

    def update_one(self, query, update):
        doc = self.docs.get(query["_id"])
        if doc is None:
            return SimpleNamespace(matched_count=0)
        doc["turns"].append(update["$push"]["turns"])
        doc["version"] += update["$inc"]["version"]
        return SimpleNamespace(matched_count=1)


class FakeCache:
    def __init__(self):
        self.items = {}
        self.offline = False

    def get(self, key):
        if self.offline:
            raise redis.ConnectionError("unavailable")
        return self.items.get(key)

    def setex(self, key, ttl, value):
        if self.offline:
            raise redis.ConnectionError("unavailable")
        self.items[key] = value


def make_chat(verdict="pass"):
    collection, cache = FakeCollection(), FakeCache()
    history = EncryptedChatHistory(collection, cache, b"t" * 32)
    store = InMemoryOrchestratorStore()
    reviewer_response = {"verdict": verdict, "reasons": []}
    if verdict == "reject":
        reviewer_response["reasons"] = [
            {"code": "UNSUPPORTED_CLAIM", "quote": "full details", "why": "unsupported"}
        ]
    writer = ScriptedLLM([GOLDEN[0][3], GOLDEN[0][3]])
    reviewer = ScriptedLLM([json.dumps(reviewer_response)] * 2)

    def factory(agent, version):
        if agent == "concierge":
            return writer
        if agent == "reviewer":
            return reviewer
        return ScriptedLLM([])

    dispatcher = AgentWorkflowDispatcher(factory)
    chat = SyntheticConciergeChat(store, dispatcher, sample_subscriber_adapters(), history)
    return chat, store, collection, cache, writer, reviewer


def test_reviewed_turns_go_through_orchestrator_and_rebuild_encrypted_history():
    chat, store, collection, cache, writer, reviewer = make_chat()
    session = chat.create_session()
    first = chat.turn(session, "What's my CRC score?")
    assert first["review_verdict"] == "pass"
    assert first["needs_human"] is False
    assert "618" in first["answer"]
    row = store.get_subscriber_run(first["run_id"], SYNTHETIC_SUBSCRIBER_TOKEN)
    assert row is not None and row.status.value == "COMPLETED"
    assert "answer" not in row.result and "question" not in row.result
    assert "What's my CRC score?" not in repr(collection.docs)
    assert "618" not in repr(collection.docs)

    chat.history.recent(session)
    assert "618" not in repr(cache.items)
    cache.offline = True
    second = chat.turn(session, "What's my CRC score?")
    assert second["review_verdict"] == "pass"
    assert "Earlier in this chat" in writer.calls[1]["user"]
    assert len(reviewer.calls) == 2
    assert len(chat.history.recent(session)) == 2


def test_chat_records_writer_and_reviewer_usage_with_run_and_synthetic_plan():
    class Connection:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, values):
            self.queries.append((sql, values))

    conn = Connection()
    observer = WorkflowObservability(None, PostgresModelUsage(lambda: conn))
    samples = iter([1.0, 1.5, 2.0, 3.0])
    model = ScriptedLLM([GOLDEN[0][3], '{"verdict":"pass","reasons":[]}'])
    model.model_version = "granite-4.2-3b-Q4_K_M"
    gateway = ModelGateway(model, sink=observer, cpu_meter=lambda: next(samples))
    history = EncryptedChatHistory(FakeCollection(), FakeCache(), b"t" * 32)
    chat = SyntheticConciergeChat(
        InMemoryOrchestratorStore(), AgentWorkflowDispatcher(gateway.client),
        sample_subscriber_adapters(), history, observability=observer,
    )
    result = chat.turn(chat.create_session(), "What's my CRC score?")
    receipts = [json.loads(values[1]) for sql, values in conn.queries
                if "INSERT INTO model_usage_outbox" in sql]
    assert [receipt["agent"] for receipt in receipts] == ["concierge", "reviewer"]
    assert [receipt["quantity"] for receipt in receipts] == [0.5, 1.0]
    assert all(receipt["run_id"] == result["run_id"] for receipt in receipts)
    assert all(receipt["subscriber_ref"] == SYNTHETIC_SUBSCRIBER_TOKEN
               and receipt["plan"] == "standard" for receipt in receipts)


def test_rejected_review_never_delivers_or_remembers_unsafe_draft():
    chat, _, _, _, _, _ = make_chat("reject")
    session = chat.create_session()
    result = chat.turn(session, "What's my CRC score?")
    assert result["review_verdict"] == "reject"
    assert result["needs_human"] is True
    assert result["answer"] == SAFE_HANDOFF
    assert chat.history.recent(session)[0]["head"] == ""


def test_stale_cache_is_refreshed_after_another_turn():
    chat, _, _, _, _, _ = make_chat()
    session = chat.create_session()
    chat.turn(session, "What's my CRC score?")
    assert len(chat.history.recent(session)) == 1
    chat.turn(session, "What's my CRC score?")
    assert len(chat.history.recent(session)) == 2


def test_unavailable_review_does_not_expose_model_draft():
    chat, _, _, _, _, _ = make_chat("unavailable")
    session = chat.create_session()
    result = chat.turn(session, "What's my CRC score?")
    assert result["review_verdict"] == "unavailable"
    assert result["needs_human"] is True
    assert result["answer"] == SAFE_HANDOFF


def test_sensitive_question_is_rejected_before_any_run_or_history_write():
    chat, store, collection, _, _, _ = make_chat()
    session = chat.create_session()
    with pytest.raises(ChatInputError, match="SENSITIVE_INPUT"):
        chat.turn(session, "my otp is 123456")
    assert not store.runs
    assert collection.docs[session]["turns"] == []


def test_missing_session_and_stopped_agent_fail_explicitly():
    chat, store, _, _, _, _ = make_chat()
    with pytest.raises(SessionNotFound):
        chat.turn("a" * 32, "What's my score?")
    session = chat.create_session()
    store.set_stopped("concierge_agent_stopped", True)
    with pytest.raises(ChatRunFailed):
        chat.turn(session, "What's my score?")


def test_local_api_and_terminal_client_use_the_reviewed_workflow():
    chat, _, _, _, _, _ = make_chat()
    key = "test-key-" + "a" * 32
    with ChatServer(("127.0.0.1", 0), chat, key) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with pytest.raises(RuntimeError, match="401"):
                _post(base + "/v1/sessions", "wrong", {})
            session = _post(base + "/v1/sessions", key, {})["session_id"]
            result = _post(base + f"/v1/sessions/{session}/turn", key, {"question": "What's my CRC score?"})
            assert result["review_verdict"] == "pass"
            assert "618" in result["answer"]
        finally:
            server.shutdown()
            thread.join()


def test_api_ctrl_c_closes_server_and_connections(monkeypatch, caplog):
    mongo, cache = Mock(), Mock()
    server = Mock()
    server.__enter__ = Mock(return_value=server)
    server.__exit__ = Mock(return_value=False)
    server.serve_forever.side_effect = KeyboardInterrupt
    monkeypatch.setenv("CHAT_API_KEY", "a" * 32)
    monkeypatch.setattr(chat_api, "load_dotenv", lambda: None)
    monkeypatch.setattr(chat_api, "build_chat", lambda: (object(), mongo, cache))
    monkeypatch.setattr(chat_api, "ChatServer", lambda *args: server)

    with caplog.at_level("INFO", logger="orchestrator.chat_api"):
        chat_api.main()

    server.__exit__.assert_called_once()
    mongo.close.assert_called_once()
    cache.close.assert_called_once()
    assert "Synthetic Concierge chat API stopped" in caplog.text
