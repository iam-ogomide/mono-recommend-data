import socket

import pytest
from pydantic import ValidationError

from agents.concierge import agent as concierge
from agents.identity_guardian import agent as guardian
from agents.income_insight import agent as income
from agents.policy_reviewer.agent import Verdict
from agents.recommendation import agent as recommendation
from .offline_agents import OfflineAgentOrchestrator


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("offline playbooks must not use the network")

    monkeypatch.setattr(socket.socket, "connect", blocked)


@pytest.mark.parametrize(
    ("playbook", "sample", "must_review"),
    [
        ("recommendation", recommendation.GOLDEN[0], False),
        ("identity_guardian", guardian.GOLDEN[0], True),
        ("income_insight", income.GOLDEN[0], False),
    ],
)
def test_offline_writer_handoff_and_independent_review(playbook, sample, must_review):
    _, facts, message = sample
    result = getattr(OfflineAgentOrchestrator(), playbook)(
        facts,
        writer_responses=[message],
        reviewer_responses=['{"verdict":"pass","reasons":[]}'],
    )

    assert result.draft.origin == recommendation.Origin.MODEL
    assert result.review.verdict == Verdict.PASS
    assert result.needs_human is must_review


@pytest.mark.parametrize(
    ("review_responses", "verdict"),
    [
        ([], Verdict.UNAVAILABLE),
        (['{"verdict":"reject","reasons":[{"code":"OTHER","quote":"","why":"unsafe"}]}'], Verdict.REJECT),
    ],
)
def test_offline_review_fails_closed(review_responses, verdict):
    _, facts, message = recommendation.GOLDEN[0]
    result = OfflineAgentOrchestrator().recommendation(
        facts, writer_responses=[message], reviewer_responses=review_responses
    )
    assert result.review.verdict == verdict
    assert result.needs_human


def test_offline_invalid_facts_are_rejected():
    with pytest.raises(ValidationError):
        OfflineAgentOrchestrator().income_insight(
            {"period_start": "2026-10-01", "period_end": "2026-10-31", "narration": "not allowed"},
            writer_responses=[],
            reviewer_responses=[],
        )


def test_offline_writer_fallback_is_held_without_model_review():
    _, facts, _ = recommendation.GOLDEN[0]
    result = OfflineAgentOrchestrator().recommendation(
        facts, writer_responses=["not JSON", "not JSON"], reviewer_responses=[]
    )
    assert result.draft.origin == recommendation.Origin.TEMPLATE
    assert result.review.verdict == Verdict.SKIPPED
    assert result.needs_human


def test_offline_concierge_uses_only_explicit_fixtures():
    result = OfflineAgentOrchestrator().concierge(
        concierge.TurnInput(question="What's my score?", plan=concierge.PlanTier.STANDARD),
        fixtures={},
        writer_responses=[],
        reviewer_responses=[],
    )
    assert result.reply.tools_called == []
    assert result.reply.facts_used == []
    assert result.reply.needs_review
    assert result.review.verdict == Verdict.SKIPPED


def test_offline_concierge_reviews_a_scripted_answer():
    _, question, plan, message = concierge.GOLDEN[0]
    result = OfflineAgentOrchestrator().concierge(
        concierge.TurnInput(question=question, plan=plan),
        fixtures=concierge.make_fixtures(),
        writer_responses=[message],
        reviewer_responses=['{"verdict":"pass","reasons":[]}'],
    )
    assert result.reply.origin == "model"
    assert result.review.verdict == Verdict.PASS
    assert not result.needs_human
