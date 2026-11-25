"""Run the managed recommendation flow with synthetic data and a local model gateway."""
from __future__ import annotations

import os
from datetime import date, datetime, timezone

import runner
from agents.policy_reviewer.agent import ReviewedDraft
from core import TriggerFacts
from model_gateway.gateway import GatewayHTTPClient
from orchestrator.recommendation import GatewayRecommendationWriter
from orchestrator.store import InMemoryOrchestratorStore


class DemoWriter:
    def __init__(self, gateway: GatewayHTTPClient) -> None:
        self.writer = GatewayRecommendationWriter.from_gateway(gateway)
        self.results: list[ReviewedDraft] = []

    def write(self, facts: TriggerFacts, bureau: str) -> ReviewedDraft:
        result = self.writer.write(facts, bureau)
        self.results.append(result)
        return result


def main() -> int:
    key = os.environ.get("GATEWAY_API_KEY")
    if not key:
        raise RuntimeError("Set GATEWAY_API_KEY before running the gateway demo.")
    gateway = GatewayHTTPClient("http://127.0.0.1:8090", key)
    if not gateway.health():
        raise RuntimeError("Model gateway is not reachable at 127.0.0.1:8090.")

    day = date(2026, 11, 20)
    writer = DemoWriter(gateway)
    deps = runner.RunnerDeps(
        subscribers=runner.FakeSubscriberSource([
            {"subscriber_id": "SYNTHETIC", "plan": "PRO", "subscription_status": "active", "cycle_day": 20}
        ]),
        lookup=runner.FakeLookup({"SYNTHETIC": "111"}),
        report_service=runner.FakeReportService({
            "111": {"bureau": "FIRST_CENTRAL", "score": 572, "non_performing_count": 0}
        }),
        snapshots=runner.InMemorySnapshotStore(),
        repayments=runner.StubRepaymentSource({}),
        recommendations=runner.InMemoryRecommendationStore(),
        decision_log=runner.InMemoryDecisionLog(),
        llm=runner.FakeLLM(),
        recommendation_writer=writer,
    )
    run, _ = runner.run_managed_daily(
        day, deps, InMemoryOrchestratorStore(),
        runner.RunnerConfig(dry_run=True, auto_publish=False),
        now=datetime(2026, 11, 20, 9, tzinfo=timezone.utc),
    )
    print(f"Synthetic run: {run.status.value}")
    for row in deps.decision_log.rows:
        print(f"Outcome: {row.outcome.value}; notes: {', '.join(row.notes)}; reasons: {', '.join(row.reasons)}")
    for result in writer.results:
        print(f"Draft ({result.draft.origin.value}): {result.draft.title}")
        print(result.draft.body)
        print(f"Reviewer (shadow): {result.review.verdict.value}")
    if run.status.value != "COMPLETED" or not writer.results:
        return 1
    print("Dry run: no recommendations saved or published.")
    if any(result.draft.origin.value != "model" or result.review.verdict.value in ("unavailable", "skipped")
           for result in writer.results):
        print("Model or reviewer did not produce a usable result.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
