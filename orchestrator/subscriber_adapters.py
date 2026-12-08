"""Subscriber-to-agent adapters for the isolated synthetic playbook test."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from agents.concierge.agent import PlanTier
from agents.identity_guardian.agent import ProtectionFacts
from agents.income_insight.agent import from_creditchek_payload
from core import (
    BureauSnapshot,
    LimitsConfig,
    PastRecommendation,
    RepaymentSummary,
    TriggerConfig,
    apply_limits,
    build_context,
    evaluate_triggers,
)


class SubscriberDataUnavailable(ValueError):
    """The selected subscriber lacks the facts required by the playbook."""


@dataclass(frozen=True)
class SyntheticItem:
    item_key: str
    item_type: str
    item_date: date
    amount_band: str = "UNKNOWN"


@dataclass(frozen=True)
class SyntheticItemSnapshot:
    subscriber_id: str
    bureau: str
    snapshot_date: date
    items: tuple[SyntheticItem, ...]


@dataclass(frozen=True)
class SyntheticSubscriber:
    subscriber_id: str
    plan: PlanTier
    current: BureauSnapshot | None = None
    previous: BureauSnapshot | None = None
    repayments: RepaymentSummary | None = None
    recommendation_history: tuple[PastRecommendation, ...] | None = None
    current_items: SyntheticItemSnapshot | None = None
    previous_items: SyntheticItemSnapshot | None = None
    income_payload: dict[str, Any] | None = None
    next_repayment: dict[str, Any] | None = None


class SyntheticSubscriberAdapters:
    """Read only explicitly provided synthetic records; never substitute demo fixtures."""

    def __init__(self, subscribers: dict[str, SyntheticSubscriber]) -> None:
        self._subscribers = dict(subscribers)

    def _subscriber(self, token: str) -> SyntheticSubscriber:
        record = self._subscribers.get(token)
        if record is None:
            raise SubscriberDataUnavailable("SYNTHETIC_SUBSCRIBER_NOT_FOUND")
        return record

    def plan(self, token: str) -> PlanTier:
        return self._subscriber(token).plan

    def _snapshots(self, record: SyntheticSubscriber) -> tuple[BureauSnapshot, BureauSnapshot | None]:
        current, previous = record.current, record.previous
        if current is None or current.score is None or current.subscriber_id != record.subscriber_id:
            raise SubscriberDataUnavailable("CURRENT_SNAPSHOT_UNAVAILABLE")
        if previous is not None and (
            previous.subscriber_id != record.subscriber_id
            or previous.bureau != current.bureau
            or previous.snapshot_date >= current.snapshot_date
            or previous.score is None
        ):
            raise SubscriberDataUnavailable("PREVIOUS_SNAPSHOT_NOT_COMPARABLE")
        return current, previous

    def recommendation(self, token: str) -> list[dict[str, Any]]:
        record = self._subscriber(token)
        current, previous = self._snapshots(record)
        if record.repayments is None or record.recommendation_history is None:
            raise SubscriberDataUnavailable("REPAYMENTS_OR_HISTORY_UNAVAILABLE")
        context = build_context(current, previous, record.repayments)
        triggered = evaluate_triggers(context, TriggerConfig())
        limits = apply_limits(
            triggered, list(record.recommendation_history), current.snapshot_date, LimitsConfig()
        )
        return [
            {"trigger_code": facts.trigger_code.value, "bureau": current.bureau, **facts.facts}
            for facts in limits.to_send
        ]

    def guardian(self, token: str) -> list[dict[str, Any]]:
        record = self._subscriber(token)
        current, previous = record.current_items, record.previous_items
        if current is None or previous is None:
            raise SubscriberDataUnavailable("ITEM_HISTORY_UNAVAILABLE")
        if (
            current.subscriber_id != record.subscriber_id
            or previous.subscriber_id != record.subscriber_id
            or current.bureau != previous.bureau
            or previous.snapshot_date >= current.snapshot_date
        ):
            raise SubscriberDataUnavailable("ITEM_HISTORY_NOT_COMPARABLE")
        previous_keys = [item.item_key for item in previous.items]
        current_keys = [item.item_key for item in current.items]
        if (
            not all(previous_keys + current_keys)
            or len(set(previous_keys)) != len(previous_keys)
            or len(set(current_keys)) != len(current_keys)
        ):
            raise SubscriberDataUnavailable("INVALID_ITEM_KEYS")
        for snapshot in (previous, current):
            for item in snapshot.items:
                ProtectionFacts.model_validate({
                    "bureau": snapshot.bureau,
                    "item_type": item.item_type,
                    "item_date": item.item_date,
                    "first_seen_date": snapshot.snapshot_date,
                    "amount_band": item.amount_band,
                })
        old_keys = set(previous_keys)
        return [
            ProtectionFacts.model_validate({
                "bureau": current.bureau,
                "item_type": item.item_type,
                "item_date": item.item_date,
                "first_seen_date": current.snapshot_date,
                "amount_band": item.amount_band,
            }).model_dump(mode="json")
            for item in current.items if item.item_key not in old_keys
        ]

    def income(self, token: str) -> dict[str, Any]:
        payload = self._subscriber(token).income_payload
        if payload is None:
            raise SubscriberDataUnavailable("INCOME_SUMMARY_UNAVAILABLE")
        return from_creditchek_payload(payload).model_dump(mode="json")

    def concierge(self, token: str) -> tuple[PlanTier, dict[str, dict[str, Any]]]:
        record = self._subscriber(token)
        current, previous = self._snapshots(record)
        answer: dict[str, Any] = {
            "matched": True,
            "bureau": current.bureau,
            "report_date": current.snapshot_date.isoformat(),
            "score": current.score,
        }
        fixtures: dict[str, dict[str, Any]] = {"credit.get_answer_pack": answer}
        if previous is not None:
            answer["previous_score"] = previous.score
            fixtures["credit.get_snapshot_diff"] = {
                "bureau": current.bureau,
                "report_date": current.snapshot_date.isoformat(),
                "previous_date": previous.snapshot_date.isoformat(),
                "changes": [{"type": "score_change", "from": previous.score, "to": current.score}],
            }
        if record.next_repayment is not None:
            fields = ("next_due_date", "next_amount", "status")
            if not all(key in record.next_repayment for key in fields):
                raise SubscriberDataUnavailable("INVALID_REPAYMENT_SCHEDULE")
            fixtures["repayment.get_schedule"] = {
                key: record.next_repayment[key] for key in fields
            }
        return record.plan, fixtures


SYNTHETIC_SUBSCRIBER_TOKEN = "subtok_000000000000000000000000"


def sample_subscriber_adapters() -> SyntheticSubscriberAdapters:
    subscriber_id = "SYNTHETIC-AGENT-1"
    previous_day, current_day = date(2026, 9, 30), date(2026, 10, 31)
    record = SyntheticSubscriber(
        subscriber_id=subscriber_id,
        plan=PlanTier.STANDARD,
        current=BureauSnapshot(subscriber_id=subscriber_id, bureau="CRC", snapshot_date=current_day, score=618),
        previous=BureauSnapshot(subscriber_id=subscriber_id, bureau="CRC", snapshot_date=previous_day, score=640),
        repayments=RepaymentSummary(subscriber_id=subscriber_id, window_start=date(2026, 8, 2), window_end=current_day),
        recommendation_history=(),
        previous_items=SyntheticItemSnapshot(subscriber_id, "CRC", previous_day, ()),
        current_items=SyntheticItemSnapshot(
            subscriber_id, "CRC", current_day,
            (SyntheticItem("synthetic-item-1", "LOAN", date(2026, 10, 12)),),
        ),
        income_payload={
            "averageMonthlyIncome": 450000, "totalMoneyReceive": 1350000,
            "totalMoneySpent": 1230000, "average_recurring_debt": 180000,
            "average_monthly_edti": 32, "balance": {
                "August 2026": 0, "September 2026": 0, "October 2026": 0,
            },
        },
        next_repayment={"next_due_date": "2026-11-20", "next_amount": 15000, "status": "active"},
    )
    return SyntheticSubscriberAdapters({SYNTHETIC_SUBSCRIBER_TOKEN: record})
