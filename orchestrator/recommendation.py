"""Recommendation agent and independent reviewer for synthetic gateway tests."""
from __future__ import annotations

from typing import Callable

from agents.policy_reviewer.agent import REVIEWER_PROMPT_VERSION, ReviewedDraft, Reviewer, combine
from agents.recommendation.agent import PROMPT_VERSION, LLMClient, Recommender
from core import TriggerFacts
from model_gateway.gateway import GatewayHTTPClient


class GatewayRecommendationWriter:
    def __init__(
        self, writer_client: LLMClient, reviewer_client: LLMClient,
        on_result: Callable[[ReviewedDraft], None] | None = None,
    ) -> None:
        if writer_client is reviewer_client:
            raise ValueError("WRITER_AND_REVIEWER_CLIENTS_MUST_BE_SEPARATE")
        self.writer = Recommender(writer_client)
        self.reviewer = Reviewer(reviewer_client)
        self.on_result = on_result

    @classmethod
    def from_gateway(cls, gateway: GatewayHTTPClient) -> GatewayRecommendationWriter:
        return cls(
            gateway.for_agent("recommendation", PROMPT_VERSION),
            gateway.for_agent("reviewer", REVIEWER_PROMPT_VERSION),
        )

    def write(self, facts: TriggerFacts, bureau: str) -> ReviewedDraft:
        draft = self.writer.write({
            **facts.facts,
            "trigger_code": facts.trigger_code.value,
            "bureau": bureau,
        })
        if draft.origin.value == "template" and draft.failed_attempt_codes and all(
            "LLM_ERROR" in codes for codes in draft.failed_attempt_codes
        ):
            raise RuntimeError("RECOMMENDATION_GATEWAY_UNAVAILABLE")
        reviewed = combine(draft, self.reviewer.review(draft), mode="shadow")
        if self.on_result is not None:
            self.on_result(reviewed)
        return reviewed
