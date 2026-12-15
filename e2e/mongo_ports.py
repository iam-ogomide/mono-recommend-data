r"""Read-only Mongo adapters for the MCP stores, built on the collections your runner already writes.

  MongoSnapshots   -> CC_MCP SnapshotStore   (latest_diff, fact_hash) over runner_bureau_snapshots
  MongoRepayments  -> CC_MCP RepaymentStore  (schedule, collection_log) over rebound_repayment_schedules

They return only what those collections really hold. Anything not stored (new facilities, enquiries,
bureau scale) is left as None, never invented. save_snapshot is refused: these adapters never write.
"""
from __future__ import annotations

import asyncio
import hashlib
from datetime import date, datetime, timezone
from typing import Any, Optional

PAID_WORDS = {"paid", "success", "successful", "completed", "settled"}


def day(v) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    return str(v)[:10]


class MongoSnapshots:
    def __init__(self, collection):
        self._c = collection

    def _latest(self, handle: str, bureau: Optional[str], n: int) -> list[dict]:
        q: dict[str, Any] = {"subscriber_id": handle}
        if bureau:
            q["bureau"] = bureau
        return list(self._c.find(q, {"_id": 0}).sort("snapshot_date", -1).limit(n))

    async def latest_diff(self, subscriber_handle: str, bureau: Optional[str]) -> Optional[dict[str, Any]]:
        docs = await asyncio.to_thread(self._latest, subscriber_handle, bureau, 2)
        if not docs:
            return None
        cur = docs[0]
        prev = docs[1] if len(docs) > 1 and docs[1].get("bureau") == cur.get("bureau") else None
        score, pscore = cur.get("score"), (prev or {}).get("score")
        both = isinstance(score, int) and isinstance(pscore, int)
        return {
            "bureau": cur.get("bureau"),
            "scale_max": None,
            "score": score,
            "previous_score": pscore,
            "score_change": (score - pscore) if both else None,
            "non_performing": cur.get("non_performing_count"),
            "new_facilities": None,
            "new_enquiries": None,
            "report_date": day(cur.get("snapshot_date")),
            "previous_report_date": day((prev or {}).get("snapshot_date")),
            "new_items": [],
        }

    async def fact_hash(self, subscriber_handle: str, bureau: Optional[str]) -> Optional[str]:
        docs = await asyncio.to_thread(self._latest, subscriber_handle, bureau, 1)
        if not docs:
            return None
        d = docs[0]
        key = f"{d.get('snapshot_id')}|{d.get('score')}|{day(d.get('snapshot_date'))}|{d.get('non_performing_count')}"
        return hashlib.sha256(key.encode()).hexdigest()

    async def save_snapshot(self, subscriber_handle, bureau, facts, raw_report) -> None:
        raise RuntimeError("read-only adapter: this store never writes")


def _paid(r: dict) -> bool:
    due, got = r.get("total_due_kobo") or 0, r.get("amount_paid_kobo") or 0
    return (due > 0 and got >= due) or str(r.get("status", "")).lower() in PAID_WORDS


class MongoRepayments:
    def __init__(self, subscribers, schedules):
        self._subs, self._sched = subscribers, schedules

    def _rows(self, handle: str) -> Optional[list[dict]]:
        d = self._subs.find_one({"subscriber_id": handle}, {"user_ref": 1})
        ref = (d or {}).get("user_ref")
        if not ref:
            return None
        rows = list(self._sched.find({"user_ref": ref}).sort("due_date", 1))
        return rows or None

    async def schedule(self, subscriber_handle: str) -> Optional[dict[str, Any]]:
        rows = await asyncio.to_thread(self._rows, subscriber_handle)
        if not rows:
            return None
        unpaid = [r for r in rows if not _paid(r)]
        nxt = unpaid[0] if unpaid else None
        return {
            "mandate_status": "active" if unpaid else "completed",
            "next_debit_date": day(nxt.get("due_date")) if nxt else None,
            "amount_due": (nxt.get("total_due_kobo") or 0) / 100 if nxt else None,
            "frequency": "monthly",
            "remaining_installments": len(unpaid),
        }

    async def collection_log(self, subscriber_handle: str, limit: int) -> Optional[list[dict[str, Any]]]:
        rows = await asyncio.to_thread(self._rows, subscriber_handle)
        if not rows:
            return None
        today = datetime.now(timezone.utc).date().isoformat()
        out = []
        for r in sorted(rows, key=lambda x: str(day(x.get("due_date"))), reverse=True):
            if str(day(r.get("due_date"))) > today:
                continue
            paid = _paid(r)
            out.append({
                "date": day(r.get("paid_at")) if paid and r.get("paid_at") else day(r.get("due_date")),
                "amount": ((r.get("amount_paid_kobo") if paid else r.get("total_due_kobo")) or 0) / 100,
                "status": "successful" if paid else "failed",
                "reason_code": None if paid else "other",
            })
            if len(out) >= limit:
                break
        return out