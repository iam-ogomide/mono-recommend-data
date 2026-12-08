# Orchestrator MVP

The Orchestrator is a durable control layer around the existing recommendation
pipeline. The gateway test modes can invoke a local model. The existing-data
test below uses vault tokens in its new PostgreSQL run records and decisions,
but the underlying snapshot prototype still uses subscriber IDs.

## State

- `orchestrator_runs`: one logical run
- `orchestrator_subscriber_runs`: one subscriber within a run
- `orchestrator_checkpoints`: stage history
- `orchestrator_stop_switches`: runtime stop controls

## Current responsibilities

- Queue one run for a date
- Queue each due subscriber once
- Check global and recommendation stop switches
- Process subscribers serially
- Persist run and subscriber state
- Persist start/completion checkpoints
- Write per-subscriber decisions, including eligibility skips, to the configured decision log
- Retry explicitly marked transient failures
- Pause or cancel runs
- Keep reruns idempotent by run ID

## Offline agent playbooks

`orchestrator.offline_agents.OfflineAgentOrchestrator` runs the supplied
Recommendation, Identity Guardian, Income Insight, and Concierge agents with
scripted model responses. Each hands its result to a separate Policy Reviewer;
review is enforced and a rejection or unavailable review requires a human.
Guardian retains its additional human-review requirement. The return value is
for evaluation only, not for delivery.

Use synthetic facts and explicitly supplied Concierge fixtures. No playbook
connects to a model, subscriber data source, NATS, or a recommendation store.
The existing daily worker is unchanged. Live use requires consent, entitlements,
scoped authorization, real fact sources, and the remaining architecture controls.
The supplied MCP prototype is not integrated as those controls.

For example, from the repository root:

```python
from orchestrator.offline_agents import OfflineAgentOrchestrator

result = OfflineAgentOrchestrator().recommendation(
    {"trigger_code": "LOW_SCORE", "bureau": "CRC", "current_score": 572, "score_line": 600},
    writer_responses=[],
    reviewer_responses=[],
)
assert result.needs_human  # template fallback, not a publishable result
```

The agents now live under `agents/`; the supplied model gateway, local inference,
and knowledge base prototypes are under `model_gateway/`, `local_inference/`,
and `knowledge_base/`. Run their offline self-tests with, for example,
`python -m agents.recommendation.agent --selftest` or
`python -m agents.concierge.agent --selftest`. The remaining prototype
dependencies are listed in `recommendation-engine-agents/requirements.txt`.

## Synthetic gateway integration

The managed recommendation flow can be exercised with the supplied Recommendation
agent and Policy Reviewer through the local model gateway. This test uses
in-memory subscriber data, snapshots, decisions and orchestrator state. The
reviewer runs in shadow mode; its verdict is recorded in the decision notes.
No recommendation is saved or published.

Start `llama-server` on `127.0.0.1:8080` with the desired model and
`LLAMA_API_KEY`. Set `GATEWAY_API_KEY` and a different `GATEWAY_ADMIN_KEY` in
the environment or root `.env`. From the repository root, start the gateway:

```powershell
.\.venv\Scripts\python.exe -m model_gateway.gateway --serve --local-model granite-4.2-3b-Q4_K_M
```

In another terminal, run:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.gateway_demo
```

The demo prints its synthetic draft and reviewer verdict. Stop the gateway with
Ctrl+C when finished. Gateway usage is currently written to a local JSONL file,
not the Cost Tracker. The demo does not connect to NATS or databases; tests
exercise the NATS handler with an in-memory store and a local test gateway.

The new writer refuses non-dry-run or auto-publish execution.

## Synthetic agent playbook events

The synthetic `local-gateway` worker also exposes the implemented playbooks
through a dedicated NATS subject: Recommendation, Identity Guardian, Income
Insight, Concierge, and Repayment Coach. Each request selects one agent and supplies only that
agent's validated synthetic facts. The orchestrator records the reviewed result
as a subscriber-run result; it does not save or publish a recommendation.
Reviews use enforce mode, and any draft that needs a person remains marked for
human review.

Start the synthetic worker as described above, with
`ORCHESTRATOR_MODEL_BACKEND=local-gateway`,
`ORCHESTRATOR_SYNTHETIC_DATA=1`, `ORCHESTRATOR_DRY_RUN=1`, and
`ORCHESTRATOR_AUTO_PUBLISH=0`. Also set
`ORCHESTRATOR_AGENT_PLAYBOOK_TESTS=1` in the worker terminal to enable the
separate agent-event consumer. Then publish one sample event per desired agent:

Optional synthetic Gemini fallback uses `ORCHESTRATOR_SYNTHETIC_GEMINI=1`,
`GEMINI_MODEL`, and `GEMINI_API_KEY`. It is disabled by default and cannot be
enabled in the existing-data gateway mode. External calls may incur charges;
use only synthetic inputs. See
[the agent test guide](../end-to-end-agent-testing-steps.md) for setup,
limitations, and verification.

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent recommendation
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent identity_guardian
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent income_insight
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent concierge
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --repayment-event failed
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --repayment-event reminder
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --repayment-event pause
```

The publisher requires `ORCHESTRATOR_TEST_NATS_URL` to point to the dedicated
synthetic test server. It uses a fixed synthetic subject token; do not adapt this
test event to real subscriber data. The Concierge test uses its built-in
synthetic fixtures. Each event creates an `agent:<name>` orchestrator run. Check
the results in the test PostgreSQL database. Model usage stays in memory unless
opt-in synthetic cost metering is enabled.

To meter these events and synthetic Concierge chat, set
`ORCHESTRATOR_AGENT_COST_TRACKING=1` and `ORCHESTRATOR_LLAMA_PID` in each
process before starting it. Apply `cost_tracker/sql/create_model_usage.sql` to
the test orchestrator database and run the cost-enabled agent worker and a
separate Cost Tracker against isolated test resources. The worker publishes
pending chat receipts only when chat uses the same test database. Recording
failures are logged without stopping the request; prices are estimates and
process-wide CPU measurement requires non-overlapping model calls. See
[the agent test guide](../end-to-end-agent-testing-steps.md) for full setup.

The worker logs each agent test's run ID, agent and final run status. A
PostgreSQL error is logged with its exception type and SQLSTATE, without
connection details or subscriber facts. A `COMPLETED` run does not by itself
mean that the model and reviewer succeeded: inspect `result` for template
fallbacks, reviewer verdicts and `needs_human`.

The Repayment Coach scenarios use only its fixed synthetic schedule and
collection log. Reminder and failed-payment messages use separate gateway
writer and reviewer clients; a rejected or unavailable review requires human
review. Model or validation failures fail the run rather than substituting a
message. The pause scenario returns `input_required` with fixed synthetic
terms, does not call either model, and does not change a mandate. Its completed
run means only that the proposal was prepared: there is no durable confirmation
or pause execution. Results are stored in the test orchestrator database; no
message is saved to the Manager or delivered.

```sql
SELECT run_id, trigger, status
FROM orchestrator_runs
WHERE trigger LIKE 'agent:%'
ORDER BY created_at DESC;

SELECT run_id, subscriber_id, status, result
FROM orchestrator_subscriber_runs
WHERE run_id LIKE 'agent-test-%'
ORDER BY created_at DESC;
```

The `all_agents_stopped` switch applies to every playbook. Individual test
switches use `<agent>_agent_stopped`, for example
`identity_guardian_agent_stopped`. This synthetic route is not a production
integration: real event sources, consent, entitlements, MCP-scoped authorization,
production policy enforcement, and budget enforcement remain prerequisites.

### Synthetic subscriber-to-agent adapters

The same worker can also retrieve a built-in **synthetic subscriber** by its
test token rather than receiving agent facts in the event:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent recommendation --subscriber
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent identity_guardian --subscriber
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent income_insight --subscriber
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent concierge --subscriber
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --subscriber --repayment-event failed
```

In the publisher terminal set `ORCHESTRATOR_SYNTHETIC_DATA=1`,
`ORCHESTRATOR_AGENT_PLAYBOOK_TESTS=1`, and the same dedicated
`ORCHESTRATOR_TEST_NATS_URL` used by the worker. The event carries a synthetic
token and agent name, not the report or income facts.

The adapters map the selected synthetic record as follows:

- Recommendation uses the existing context, trigger and sending-limit rules
  with that record's snapshots, repayment summary and history.
- Guardian compares two same-subscriber, same-bureau synthetic item snapshots
  with stable synthetic item keys, and supplies only type, dates and amount band.
- Income Insight uses its existing CreditChek payload mapper.
- Concierge receives only that subscriber's score, comparable score changes,
  and available next repayment; missing tools do not use default fixtures.
- Repayment Coach accepts only the fixed synthetic token and uses its own
  fixed synthetic collection and schedule fixtures, not real subscriber data.

An unknown subscriber, missing required data, or mismatched history fails the
run; no matching triggers produces `NO_TRIGGER`. Results are still persisted in
the test orchestrator database and are not delivered. The synthetic sources and
item keys are test contracts, **not integrations with real collections or
webhooks**. Existing subscriber data sources for Income Insight and Guardian,
the ownership/join keys, and their actual schemas still need confirmation. Do not
point these adapters at real subscribers without the architecture's consent,
authorization, scoped data-access, and budget controls.

## Synthetic Concierge chat through the orchestrator

This local test provides a terminal chat and an HTTP API. Every turn uses the
synthetic subscriber adapter, creates a PostgreSQL orchestrator run, invokes the
Concierge through the local model gateway, and applies the Policy Reviewer in
enforce mode. A rejected or unavailable model review returns a fixed human-review
message rather than the draft. The review verdict and run ID are visible.

MongoDB stores AES-256-GCM encrypted conversation turns. Redis holds an encrypted
short-lived session cache; if Redis is unavailable during a turn, the service
logs a warning and reconstructs it from MongoDB. PostgreSQL stores run and
review metadata, not the question or answer. Retain the same encryption key
securely across restarts or existing conversations cannot be decrypted.

This is **synthetic only**, not the architecture's live chat service. It has no
subscriber authentication, consent, entitlement service, scoped authorization,
MCP access, streaming, or production budget enforcement. The local API key is
only a test access key, not subscriber authorization. The identifier filter is
not a guarantee that all personal data is detected. Do not enter real personal
or subscriber data. Use one API server process; concurrent server processes
sharing sessions are not supported. The API does not use NATS.

### Setup

1. Start the local llama-server on `127.0.0.1:8080` using your `LLAMA_API_KEY`.
2. Use a dedicated test PostgreSQL database and apply `orchestrator/schema.sql`
   to it. Use a separate test MongoDB database and a test Redis instance or
   isolated Redis database. Do not point these settings at real data. Connection
   string comparisons cannot detect every alias of a shared service.
3. In a PowerShell terminal at the project root, configure the test services:

```powershell
$env:CHAT_SYNTHETIC_MODE = "1"
$env:ORCHESTRATOR_SYNTHETIC_DATA = "1"
$env:ORCHESTRATOR_TEST_DATABASE_URL = "<dedicated PostgreSQL test URL>"
$env:CHAT_TEST_MONGO_URI = "<test MongoDB connection URL>"
$env:CHAT_TEST_MONGO_DB = "agent_workflow_chat_test"
$env:CHAT_TEST_REDIS_URL = "<test Redis URL>"
```

Set `LLAMA_API_KEY`, `CHAT_API_KEY` (at least 32 characters), and
`CHAT_ENCRYPTION_KEY` in the same terminal. The encryption key must be URL-safe
base64 encoding of 32 random bytes. Generate and store both chat keys using your
approved secrets manager; do not commit them or paste them into chat. The
llama-server key must match the one used when starting the model server.

4. Start the API and leave it running:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.chat_api
```

5. In another terminal, set the same `CHAT_API_KEY` and start the chat:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.chat_cli
```

Enter questions such as `What's my CRC score?`; type `/quit` to exit. To resume
a prior synthetic session, use `--session <session-id>` with the same server
configuration and encryption key.

The API listens only on `127.0.0.1:8091` by default. It requires the
`Authorization: Bearer <CHAT_API_KEY>` header. `POST /v1/sessions` with `{}` creates
a session; `POST /v1/sessions/<session-id>/turn` with
`{"question":"What's my CRC score?"}` submits a turn. A response includes
`answer`, `review_verdict`, `needs_human` and `run_id`. `COMPLETED` describes
the orchestration, not a successful reviewer verdict: a template or refusal
may have a `skipped` review.

## Database-backed synthetic gateway test

The NATS worker also has an **opt-in synthetic test mode** connecting subscriber
selection, stored bureau reports, repayment summaries, trigger rules,
Recommendation, and the shadow Policy Reviewer. The default worker and its
scheduled NATS subject remain unchanged.

Before using this mode:

1. Confirm that the selected subscribers **and their associated bureau reports
   and repayment records** are synthetic. Do not use real subscriber data.
2. Provide a dedicated test NATS server with JetStream enabled and a separate
   PostgreSQL test database. Apply `orchestrator/schema.sql` to that test database.
   The test worker creates or updates JetStream streams, so do not point it at
   a shared server. Use distinct test-only MongoDB snapshot and decision-log
   collections; the worker writes to them even in dry-run mode.
3. Configure the existing MongoDB connection, `REPORT_SOURCE_COLLECTION` and
   other report/repayment settings as for the normal worker. Use synthetic
   sources and make sure any existing recommendation history consulted for
   the selected IDs is also synthetic.
4. Start `llama-server` on `127.0.0.1:8080` and set `LLAMA_API_KEY` to its
   key. The worker checks the local model server at startup.

Set the following in the root `.env` or in **both** PowerShell terminals,
substituting your dedicated test resources and synthetic subscriber IDs:

```powershell
$env:ORCHESTRATOR_MODEL_BACKEND = "local-gateway"
$env:ORCHESTRATOR_DRY_RUN = "1"
$env:ORCHESTRATOR_AUTO_PUBLISH = "0"
$env:ORCHESTRATOR_SYNTHETIC_DATA = "1"
$env:ORCHESTRATOR_TEST_SUBSCRIBER_IDS = "SYNTHETIC-1"
$env:ORCHESTRATOR_TEST_NATS_URL = "nats://127.0.0.1:5222"
$env:ORCHESTRATOR_TEST_DATABASE_URL = "<dedicated PostgreSQL test database URL>"
$env:ORCHESTRATOR_TEST_SNAPSHOTS_COLLECTION = "gateway_test_snapshots"
$env:ORCHESTRATOR_TEST_DECISION_COLLECTION = "gateway_test_decisions"
$env:ORCHESTRATOR_SHOW_SYNTHETIC_DRAFT = "1"
```

`ORCHESTRATOR_SYNTHETIC_DATA=1` is your confirmation of the source data, not an
automatic data check. The test NATS server and PostgreSQL database must really
be separate: comparing connection strings cannot detect every alias. The test
collection names must not overlap regular output or input collections.
`ORCHESTRATOR_SHOW_SYNTHETIC_DRAFT=1` prints generated drafts to the worker
terminal; omit it if the terminal output should not contain test data.

In the first terminal, start the worker:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_worker
```

In the second, publish one request. Choose a date on which the selected
subscriber's cycle is due:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_gateway_test --date 2026-11-20
```

The test uses its own NATS subject and durable consumer and does not start the
daily scheduler or use the configured Redis lock. Vault access must be
disabled (`ORCHESTRATOR_USE_VAULT` must not be `1`). Check the worker output and
the test PostgreSQL run/subscriber rows and MongoDB decision log for the
outcome, triggers and `REVIEW:...` note. A run can complete without a model
call if no subscriber is due, no trigger fires, or a sending limit suppresses
it. A reviewer verdict of `unavailable` is not a successful review. In
dry-run mode the generated recommendation is not saved or published; the
optional terminal preview is the only copy of the draft.

This mode embeds the same gateway component inside the worker, with the
external tier disabled, and sends requests directly to localhost without
proxies or redirects. It does **not** use the separate HTTP gateway service or
its API/admin keys. Usage events are in memory for the test, not persisted or
enforced by the Cost Tracker. `ORCHESTRATOR_LOCAL_MODEL` can override the
default `granite-4.2-3b-Q4_K_M` model label.

This is not production-ready: consent, entitlements, scoped tool access,
policy enforcement, and budget controls remain necessary for real subscribers.

## Existing-data local gateway development test

This separate, explicitly opted-in mode reads selected existing subscribers,
their stored reports, repayment schedules and recommendation history. It uses
the existing NATS, MongoDB and orchestrator PostgreSQL connections; it does not
create subscriber data. The test is manual, dry-run only, does not publish,
and never enables the gateway's external model tier. It saves no
recommendations unless the separate `ORCHESTRATOR_SAVE_DRAFTS=1` Phase 1
development option is enabled. That option stores drafts for local approval,
not delivery; see [Recommendation Manager](../recommendation_manager/README.md).

**This is an unprotected development test, not the architecture's authorized
production path.** Subscriber consent, entitlements, scoped authorization,
policy checks and Cost Tracker enforcement are not implemented in this path.
Only run it where the selected records' use is permitted and the operator is
authorized. The vault is an in-process development implementation, not a
service boundary. Mongo snapshot documents still contain subscriber IDs and
score facts and are not encrypted by the application; existing run/history
records are not migrated. Configure appropriate database permissions and
encryption separately.

The worker requires each selected subscriber to have a distinct, correctly
formed `pii_token` referring to an active vault record, and uses the vault to
resolve its BVN. Missing, malformed or erased tokens fail startup. The
PostgreSQL decision log, new run/subscriber records and checkpoints use vault
tokens in place of subscriber IDs. Run results may contain credit facts; protect
the PostgreSQL database accordingly. Snapshot writes use the **existing**
`RUNNER_SNAPSHOTS` collection and may replace a same-subscriber, bureau and
date snapshot. The audit database receives vault access events. Test decisions
are written to the new `orchestrator_decision_log` PostgreSQL table; they are
not written to the MongoDB decision-log collection.

Before starting:

1. Select the permitted subscriber IDs and confirm their vault tokens are
   provisioned. Do not copy tokens or identifiers into logs or chat. Existing
   token migration and vault setup are described in [PII-VAULT.md](../PII-VAULT.md).
   Migration writes to the vault and subscriber collection only when explicitly
   requested; it is not run automatically.
2. Set up `VAULT_KEKS`, `VAULT_KEK_CURRENT`, `VAULT_LOOKUP_KEY` and
   `AUDIT_DATABASE_URL` and apply the audit schema as described in that guide.
   The existing MongoDB connections, `NATS_URL`, `ORCHESTRATOR_DATABASE_URL`,
   and `REPORT_SOURCE_COLLECTION` must also be configured.
3. Have an administrator apply [schema.sql](schema.sql) to the existing
   orchestrator database. This includes the new `orchestrator_decision_log`
   table. The worker checks for that table but does not apply schema changes.
4. Start the existing local `llama-server` on `127.0.0.1:8080` with its
   `LLAMA_API_KEY`, dedicated to this test. Set `ORCHESTRATOR_LLAMA_PID` to
   its process ID. The worker verifies the model server and CPU meter.
5. Apply the Cost Tracker schemas and start its worker as described in
   [end-to-end-testing-steps.md](../end-to-end-testing-steps.md). Local model
   CPU receipts use placeholder prices and are not actual bills.

From the repository root in PowerShell, set the following for the worker,
substituting the selected IDs locally:

```powershell
$env:ORCHESTRATOR_MODEL_BACKEND = "local-gateway-existing"
$env:ORCHESTRATOR_UNPROTECTED_DATA_TEST = "1"
$env:ORCHESTRATOR_USE_VAULT = "1"
$env:ORCHESTRATOR_DRY_RUN = "1"
$env:ORCHESTRATOR_AUTO_PUBLISH = "0"
$env:ORCHESTRATOR_TEST_SUBSCRIBER_IDS = "<selected-subscriber-id>"
$env:ORCHESTRATOR_LLAMA_PID = "<llama-server-process-id>"
.\.venv\Scripts\python.exe -m orchestrator.run_worker
```

In another terminal, use a run date matching the selected subscriber's cycle:

```powershell
$env:ORCHESTRATOR_UNPROTECTED_DATA_TEST = "1"
.\.venv\Scripts\python.exe -m orchestrator.publish_gateway_test --existing --date 2026-11-20
```

`NATS_URL` is read from the environment or root `.env`. This mode checks the
existing `CCQ_EVENTS` stream instead of updating stream configuration; it
creates/uses its own durable consumer and publishes to a separate subject.
The daily scheduler and Redis lock are not used in this mode. Streams,
consumer state, snapshots, PostgreSQL run state, decisions and vault audit
events are still written. A completed run does not prove a model call occurred:
the subscriber may not be due, facts may be unavailable, no trigger may fire,
or history may suppress the trigger.

Inspect `orchestrator_runs`, `orchestrator_subscriber_runs` and
`orchestrator_decision_log` in the orchestrator database using the printed run
ID. The decision includes the outcome, trigger and shadow-review notes. The
draft is not saved or printed by default. To inspect it locally, explicitly set
`ORCHESTRATOR_SHOW_EXISTING_DRAFT=1` in the worker terminal before starting it.
This prints the draft and credit facts to the terminal, where they may be
retained in terminal logs or visible to others. Do not share that output.
`ORCHESTRATOR_SHOW_SYNTHETIC_DRAFT` does not enable this preview. A template
fallback or an unavailable/skipped reviewer is not a successful
model-and-reviewer result.

## Worker progress

The NATS worker prints startup, run and subscriber progress, failures, retries,
and dead-letter events to the terminal. Subscriber identifiers, exception
messages, connection strings, and record contents are not included in these
progress logs. Run and subscriber status remain available in PostgreSQL.
Press Ctrl+C once to stop the worker and wait for it to close its connections.

## PostgreSQL setup

Apply `orchestrator/schema.sql` to the shared orchestrator database.

```python
import psycopg
from orchestrator import OrchestratorService, PostgresOrchestratorStore

store = PostgresOrchestratorStore(
    lambda: psycopg.connect("postgresql://user:password@host/database")
)
```

## NATS worker

Set `NATS_URL` and `ORCHESTRATOR_DATABASE_URL`, then publish or consume run
requests through JetStream:

```powershell
$env:NATS_URL = "nats://localhost:4222"
$env:ORCHESTRATOR_DATABASE_URL = "postgresql://..."
python -m orchestrator.run_worker
```

NATS worker defaults to dry-run and never publishes recommendations. Set
`ORCHESTRATOR_DRY_RUN=0` to save recommendations. Set
`ORCHESTRATOR_AUTO_PUBLISH=1` only after human approval is configured.

## Redis and recovery

When `REDIS_HOST` and `REDIS_PASSWORD` are configured, the worker uses Redis
to prevent duplicate subscriber processing within a run. Redis locks expire
after 15 minutes and PostgreSQL remains the source of truth.

Call `service.reconcile(run_id)` after a worker restart to return interrupted
`RUNNING` subscriber work to a retryable state.

The runner can use the PostgreSQL store without exposing PostgreSQL details in
source control:

```powershell
$env:ORCHESTRATOR_DATABASE_URL = "postgresql://..."
python runner.py --managed --managed-setup --date 2026-11-20
python runner.py --managed --date 2026-11-20 --only SUB-0001
```
