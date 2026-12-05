from __future__ import annotations

from enum import Enum
from typing import Any, Callable

from agents.concierge import agent as concierge
from agents.identity_guardian import agent as guardian
from agents.income_insight import agent as income
from agents.policy_reviewer import agent as policy
from agents.recommendation import agent as recommendation
from core import TriggerFacts
from .subscriber_adapters import SyntheticSubscriberAdapters
from .repayment_workflow import PROMPT_VERSION as REPAYMENT_PROMPT_VERSION
from .repayment_workflow import REVIEW_PROMPT_VERSION as REPAYMENT_REVIEW_PROMPT_VERSION
from .repayment_workflow import SyntheticRepaymentWorkflow


class AgentPlaybook(str, Enum):
    RECOMMENDATION = "recommendation"
    IDENTITY_GUARDIAN = "identity_guardian"
    INCOME_INSIGHT = "income_insight"
    CONCIERGE = "concierge"
    REPAYMENT_COACH = "repayment_coach"


class AgentWorkflowDispatcher:
    """Route one validated, synthetic playbook request through its writer and reviewer."""

    def __init__(
        self,
        client_factory: Callable[[str, str], recommendation.LLMClient],
    ) -> None:
        self.recommendation_writer = recommendation.Recommender(
            client_factory("recommendation", recommendation.PROMPT_VERSION)
        )
        self.recommendation_reviewer = policy.Reviewer(
            client_factory("reviewer", policy.REVIEWER_PROMPT_VERSION)
        )
        self.guardian_writer = guardian.Guardian(
            client_factory("guardian", guardian.GUARDIAN_PROMPT_VERSION)
        )
        self.guardian_reviewer = guardian.GuardianReviewer(
            client_factory("reviewer", policy.REVIEWER_PROMPT_VERSION)
        )
        self.income_writer = income.IncomeInsight(
            client_factory("income", income.PROMPT_VERSION)
        )
        self.income_reviewer = income.IncomeReviewer(
            client_factory("reviewer", policy.REVIEWER_PROMPT_VERSION)
        )
        self.concierge_client = client_factory("concierge", concierge.PROMPT_VERSION)
        self.concierge_writer = concierge.Concierge(self.concierge_client)
        self.concierge_reviewer = concierge.ConciergeReviewer(
            client_factory("reviewer", policy.REVIEWER_PROMPT_VERSION)
        )
        self.repayment_workflow = SyntheticRepaymentWorkflow(
            client_factory("repayment_coach", REPAYMENT_PROMPT_VERSION),
            client_factory("reviewer", REPAYMENT_REVIEW_PROMPT_VERSION),
        )

    def dispatch(
        self, agent_name: str, payload: dict[str, Any], *,
        subject_token: str | None = None, run_id: str | None = None,
    ) -> dict[str, Any]:
        agent = AgentPlaybook(agent_name)
        request = dict(payload)
        request.pop("agent", None)

        if agent is AgentPlaybook.REPAYMENT_COACH:
            if set(request) != {"repayment_event"} or not isinstance(request["repayment_event"], str):
                raise ValueError("INVALID_REPAYMENT_TEST_REQUEST")
            return self.repayment_workflow.run(request["repayment_event"], subject_token or "", run_id or "")

        if agent is AgentPlaybook.RECOMMENDATION:
            bureau = request.pop("bureau")
            trigger_code = request.pop("trigger_code")
            facts = TriggerFacts(trigger_code=trigger_code, facts=request)
            draft = self.recommendation_writer.write(
                {
                    **facts.facts,
                    "trigger_code": facts.trigger_code.value,
                    "bureau": bureau,
                }
            )
            result = policy.combine(
                draft, self.recommendation_reviewer.review(draft), mode="enforce"
            )
        elif agent is AgentPlaybook.IDENTITY_GUARDIAN:
            draft = self.guardian_writer.write(request)
            result = guardian.combine_alert(
                draft, self.guardian_reviewer.review(draft), mode="enforce"
            )
        elif agent is AgentPlaybook.INCOME_INSIGHT:
            draft = self.income_writer.write(request)
            result = income.combine_tip(
                draft, self.income_reviewer.review(draft), mode="enforce"
            )
        else:
            reply = self.concierge_writer.answer(request)
            result = concierge.combine_reply(
                reply,
                self.concierge_reviewer.review(concierge.review_view(reply)),
                mode="enforce",
            )

        serialized = result.model_dump(mode="json")
        serialized["agent"] = agent.value
        serialized["outcome"] = "COMPLETED"
        return serialized

    def dispatch_subscriber(
        self,
        agent_name: str,
        token: str,
        adapters: SyntheticSubscriberAdapters,
        *,
        question: str = "Why did my score drop?",
        summary: str = "",
        run_id: str | None = None,
        repayment_event: str = "failed",
    ) -> dict[str, Any]:
        agent = AgentPlaybook(agent_name)
        if agent is AgentPlaybook.REPAYMENT_COACH:
            return self.repayment_workflow.run(repayment_event, token, run_id or "")
        if agent is AgentPlaybook.RECOMMENDATION:
            requests = adapters.recommendation(token)
        elif agent is AgentPlaybook.IDENTITY_GUARDIAN:
            requests = adapters.guardian(token)
        elif agent is AgentPlaybook.INCOME_INSIGHT:
            requests = [adapters.income(token)]
        else:
            plan, fixtures = adapters.concierge(token)
            writer = concierge.Concierge(self.concierge_client, fixtures=fixtures)
            reply = writer.answer(concierge.TurnInput(question=question, summary=summary, plan=plan))
            result = concierge.combine_reply(
                reply,
                self.concierge_reviewer.review(concierge.review_view(reply)),
                mode="enforce",
            )
            return {"agent": agent.value, "outcome": "COMPLETED", **result.model_dump(mode="json")}

        if not requests:
            return {"agent": agent.value, "outcome": "NO_TRIGGER", "results": []}
        return {
            "agent": agent.value,
            "outcome": "COMPLETED",
            "results": [self.dispatch(agent.value, request) for request in requests],
        }
