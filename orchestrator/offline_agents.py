"""Offline agent playbooks using scripted model responses and explicit fixtures."""
from __future__ import annotations

from typing import Any

from agents.concierge import agent as concierge
from agents.identity_guardian import agent as guardian
from agents.income_insight import agent as income
from agents.policy_reviewer import agent as policy
from agents.recommendation import agent as recommendation


class OfflineAgentOrchestrator:
    """Run supplied agents without model, data-service, or network connections."""

    def recommendation(
        self,
        facts: dict[str, Any],
        *,
        writer_responses: list[str],
        reviewer_responses: list[str],
    ) -> policy.ReviewedDraft:
        writer = recommendation.Recommender(recommendation.ScriptedLLM(writer_responses))
        reviewer = policy.Reviewer(recommendation.ScriptedLLM(reviewer_responses))
        draft = writer.write(facts)
        return policy.combine(draft, reviewer.review(draft), mode="enforce")

    def identity_guardian(
        self,
        facts: dict[str, Any],
        *,
        writer_responses: list[str],
        reviewer_responses: list[str],
    ) -> guardian.ReviewedAlert:
        writer = guardian.Guardian(recommendation.ScriptedLLM(writer_responses))
        reviewer = guardian.GuardianReviewer(recommendation.ScriptedLLM(reviewer_responses))
        draft = writer.write(facts)
        return guardian.combine_alert(draft, reviewer.review(draft), mode="enforce")

    def income_insight(
        self,
        facts: dict[str, Any],
        *,
        writer_responses: list[str],
        reviewer_responses: list[str],
    ) -> income.ReviewedTip:
        writer = income.IncomeInsight(recommendation.ScriptedLLM(writer_responses))
        reviewer = income.IncomeReviewer(recommendation.ScriptedLLM(reviewer_responses))
        draft = writer.write(facts)
        return income.combine_tip(draft, reviewer.review(draft), mode="enforce")

    def concierge(
        self,
        turn: concierge.TurnInput,
        *,
        fixtures: dict[str, dict[str, Any]],
        writer_responses: list[str],
        reviewer_responses: list[str],
    ) -> concierge.ReviewedReply:
        writer = concierge.Concierge(recommendation.ScriptedLLM(writer_responses), fixtures=fixtures)
        reviewer = concierge.ConciergeReviewer(recommendation.ScriptedLLM(reviewer_responses))
        reply = writer.answer(turn)
        review = reviewer.review(concierge.review_view(reply))
        return concierge.combine_reply(reply, review, mode="enforce")
