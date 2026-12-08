# Cost Tracker

The tracker consumes cost receipts from the repository's NATS JetStream
`CCQ_USAGE` stream, prices them in naira, writes the official ledger to
PostgreSQL, and updates Redis spend/quota counters. It does not charge users.

The architecture HTML in the repository describes this as a gateway-to-Cost
Tracker flow. The recommendation runner currently reads bureau reports that
have already been stored, so those reads are not counted as new bureau pulls.
Gateways should publish receipts when billable usage actually occurs.

## Existing-data development metering

The opt-in orchestrator existing-data dry run records model attempts in
`model_usage` and their CPU cost receipts in `model_usage_outbox`, in
`ORCHESTRATOR_DATABASE_URL`. The outbox publishes to `CCQ_USAGE`; this worker
prices receipts into `cost_ledger` and updates Redis. The receipt includes the
subscriber token, actual plan, run, agent, exact model, and CPU seconds.
The measurement also records outcome, elapsed time and available token counts.
Writer retries and reviewer attempts are separate; an invalid response reused
as a last resort is not counted twice.

Set `ORCHESTRATOR_LLAMA_PID` to the process ID of the dedicated local
`llama-server`. CPU time is the process's user plus system CPU delta around
each request, not elapsed time. It can include unrelated work, so other clients
must not use that process. A timed-out request may continue running on the
server after measurement ends; that later CPU time cannot be attributed here.
Missing measurements are warned about and are not priced as zero.

The Granite 4.2 rate in `config/prices.yaml` is a **placeholder**, so ledger
amounts are development estimates, not actual bills. If PostgreSQL is down
when a measurement is made, it can be lost and a warning is logged. Stored
outbox receipts are retried after bus failures or worker restart; inspect
`bad_receipts` if the consumer logs that a receipt was set aside. Vault audit
remains fail-closed. This is not production-ready.
Older `model_usage` rows without CPU measurements cannot be priced accurately
by this integration; it only creates receipts for new measured calls.

## Synthetic agent and chat metering

Set `ORCHESTRATOR_AGENT_COST_TRACKING=1` and `ORCHESTRATOR_LLAMA_PID` in the
synthetic agent worker and, separately, in the synthetic chat API. The setting
is opt-in and does not enable real-user agent workflows. Writer and reviewer
attempts use the existing `model_usage` and `model_usage_outbox` tables in
`ORCHESTRATOR_TEST_DATABASE_URL`; their run ID and the synthetic subscriber
token and plan are recorded. Deterministic work with no model call creates no
model receipt. When synthetic Gemini fallback is enabled, reported input and
output tokens create separate `external-llm:input` and `external-llm:output`
receipts for each attempt. Missing token counts are warned about, not priced
as zero; failed requests can incur provider charges without reporting usage.

The synthetic agent worker publishes pending receipts, including chat receipts
when both use the same test PostgreSQL database. The chat API itself does not
publish them: if the worker is down, saved receipts remain pending until a
cost-enabled worker restarts against that database. Run a separate Cost Tracker
consumer on the same dedicated test NATS server with a dedicated test ledger
database and Redis instance. See
[the agent test guide](../end-to-end-agent-testing-steps.md) for setup and SQL.
Do not mix test receipts or counters with existing-data resources.

Measurement and usage persistence are best-effort: a failure logs a warning,
the request continues, and an unsaved measurement cannot be replayed. Saved
receipts are retried. CPU is measured for the whole llama-server process, so
do not overlap calls from the agent worker, chat, or other clients; timeout
work may also make attribution inaccurate. Both local and external prices
remain placeholders and do not represent actual bills.

## Run the consumer

From the repository root, set these values in the environment or `.env`:

- `NATS_URL`
- `USD_TO_NGN` (current naira-per-dollar rate)
- `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` (and optional `DB_PORT`,
  `DB_SSLMODE`)
- `REDIS_HOST`, `REDIS_PASSWORD` (and optional `REDIS_PORT`,
  `REDIS_USERNAME`, `REDIS_SSL`)

Apply the SQL files in `cost_tracker/sql/` to the PostgreSQL database, then run:

```powershell
python -m cost_tracker.run_worker
```

Apply `create_model_usage.sql` to the orchestrator database; apply
`create_ledger.sql`, `add_ledger_run_id.sql`, and `create_bad_receipts.sql`,
in that order, to the Cost Tracker database (`DB_NAME`). For an existing
ledger, `add_ledger_run_id.sql` adds the required column. These can be
different databases. To check existing streams without creating or changing
them, set `COST_TRACKER_EXISTING_STREAMS=1`; `CCQ_USAGE` must cover
`ccq.usage.>` and `CCQ_DEAD` must cover `ccq.dead.>`. Without that setting,
the worker creates or updates the standard streams.

The worker uses the existing `event_bus` stream and consumer machinery. A
gateway can publish a `UsageEvent` with `publish_usage_receipt`; the anonymous
subscriber reference must be the vault's `subtok_...` token, never a BVN, name,
phone, email, or raw subscriber identifier.

Example receipt:

```python
from cost_tracker import publish_usage_receipt
from cost_tracker.usage_event import UsageEvent
from event_bus import EventPublisher

receipt = UsageEvent(
    source="model_gateway",
    tier="external",
    item="external-llm:input",
    quantity=1200,
    unit="tokens",
    plan="standard",
    subscriber_ref="subtok_ab12ab12ab12ab12ab12ab12",
)
await publish_usage_receipt(EventPublisher(js), receipt)
```

JetStream redelivers unacknowledged messages. PostgreSQL deduplicates ledger
rows by `event_id`, and Redis uses an atomic event marker so a replay cannot
double-count totals; a redelivery also repairs counters if Redis failed after
the ledger commit. Redis event markers persist; agree on a retention/rebuild
policy before scaling the tracker to high-volume traffic.

## Configuration and limits

`config/prices.yaml` and `config/budgets.yaml` are placeholders and must be
replaced with approved prices, plans, budgets, and current exchange-rate
operations before production use. The tracker currently keeps budget
enforcement disabled (`CHECK_LIMITS = False`) per the original business
decision; the enforcement helper is not a wallet debit or gateway control.

Dependencies are already listed in the repository's root `requirements.txt`.
