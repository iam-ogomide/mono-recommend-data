# End-to-end testing steps

This is a development dry run using existing data and services. Consent and
policy controls are not yet implemented. It can write audit entries, PostgreSQL
run records and MongoDB snapshots, including replacing a snapshot for the same
subscriber, bureau and date. By default it does not save or publish
recommendations. An explicit Phase 1 option can save drafts for local review;
it never publishes or delivers them.

Use only records and services you are authorized to test. Commands below assume
PowerShell and the project root. Keep the llama-server, Cost Tracker and
orchestrator terminals open while publishing the test. Each terminal has its
own environment variables; a value set in one is not automatically set in
another. Commands use `127.0.0.1:4222` as the NATS address: if your server is
elsewhere, use the same actual address in every terminal instead.

## 1. Check your `.env`

Confirm these settings are configured in the project root `.env` or in each
relevant terminal's environment:

| Setting | Purpose |
|---|---|
| `MONGO_URI`, `MONGO_DB` | Existing subscriber and snapshot database |
| `SUBSCRIBERS_COLLECTION` | Existing subscriber collection |
| `REPORT_SOURCE_COLLECTION` | Existing stored bureau reports |
| `NATS_URL` | Existing NATS server |
| `ORCHESTRATOR_DATABASE_URL` | Existing orchestrator PostgreSQL database |
| `AUDIT_DATABASE_URL` | PostgreSQL audit database |
| `VAULT_KEKS`, `VAULT_KEK_CURRENT`, `VAULT_LOOKUP_KEY` | Existing vault keys |
| `LLAMA_API_KEY` | Local key used by llama-server |
| `DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | Cost Tracker PostgreSQL database |
| `REDIS_HOST`, `REDIS_PASSWORD` | Cost Tracker Redis counters |
| `USD_TO_NGN` | Positive exchange rate required by the Cost Tracker worker |

Report and repayment settings can use the existing `REPORT_*` and `REBOUND_*`
values, or fall back to the main MongoDB connection. Do not share keys or
connection strings. Do not replace existing vault keys: they are needed to
decrypt existing tokens.

`USD_TO_NGN` is the number of naira for one US dollar. For testing you can
put `USD_TO_NGN=1500` in `.env`; this is an example, not a current rate. Use
an appropriate current rate for meaningful estimates. The configured model
price is also a placeholder.

To check whether the required values are present without printing them:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
@'
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")
names = [
    "MONGO_URI", "MONGO_DB", "SUBSCRIBERS_COLLECTION",
    "REPORT_SOURCE_COLLECTION", "NATS_URL", "ORCHESTRATOR_DATABASE_URL",
    "AUDIT_DATABASE_URL", "VAULT_KEKS", "VAULT_KEK_CURRENT",
    "VAULT_LOOKUP_KEY", "LLAMA_API_KEY", "DB_HOST", "DB_NAME",
    "DB_USER", "DB_PASSWORD", "REDIS_HOST", "REDIS_PASSWORD", "USD_TO_NGN",
]
for name in names:
    print(f"{name}: {'set' if os.getenv(name) else 'MISSING'}")
'@ | .\.venv\Scripts\python.exe -
```

Set any missing values before proceeding. This checks presence only, not
validity or connectivity. Existing environment variables take precedence over
`.env`, so check each terminal if it has different values set.

## 2. Run the SQL in DBeaver

Connect to the PostgreSQL database referenced by `ORCHESTRATOR_DATABASE_URL`.
If the earlier orchestrator schema is already installed, run the new table:

```sql
CREATE TABLE IF NOT EXISTS orchestrator_decision_log (
    run_id text NOT NULL,
    subscriber_token text NOT NULL,
    decision jsonb NOT NULL,
    PRIMARY KEY (run_id, subscriber_token)
);
```

If the orchestrator tables were never created, instead run the complete
`orchestrator\schema.sql` file in the project.

For model measurements and their receipt outbox, run
`cost_tracker\sql\create_model_usage.sql` in the orchestrator database. In the
Cost Tracker database named by `DB_NAME`, run these files in order:

1. `cost_tracker\sql\create_ledger.sql`
2. `cost_tracker\sql\add_ledger_run_id.sql`
3. `cost_tracker\sql\create_bad_receipts.sql`

The databases can be the same or different. Review these changes before
applying them to an existing database; the second file adds a column to an
existing ledger. The worker does not apply the SQL automatically.

To test the optional Phase 1 draft Manager, also run
`recommendation_manager\schema.sql` in the orchestrator database. The new
tables contain recommendation text, credit facts and shadow-review comments;
restrict database access and use appropriate encryption.

Check that the tables are visible:

```sql
SELECT
    to_regclass('orchestrator_runs') AS runs,
    to_regclass('orchestrator_subscriber_runs') AS subscriber_runs,
    to_regclass('orchestrator_checkpoints') AS checkpoints,
    to_regclass('orchestrator_stop_switches') AS stop_switches,
    to_regclass('orchestrator_decision_log') AS decision_log,
    to_regclass('model_usage') AS model_usage,
    to_regclass('model_usage_outbox') AS model_usage_outbox,
    to_regclass('recommendation_drafts') AS drafts,
    to_regclass('recommendation_draft_events') AS draft_events;
```

None should be `NULL` when testing draft storage. DBeaver must use the same
database and schema as the worker.

In the Cost Tracker database (`DB_NAME`), check:

```sql
SELECT to_regclass('cost_ledger') AS ledger,
       to_regclass('bad_receipts') AS bad_receipts;
```

Neither should be `NULL`. If the ledger already existed, also verify the
`run_id` column:

```sql
SELECT column_name FROM information_schema.columns
WHERE table_schema = current_schema()
  AND table_name = 'cost_ledger' AND column_name = 'run_id';
```

The query should return one row.

In the database referenced by `AUDIT_DATABASE_URL`, the vault also needs the
audit schema. If it is not already set up, have the database administrator
review and run `audit_logs\audit_schema.sql`. It creates functions and triggers
and replaces existing triggers with those names; do not rerun it on a shared
database without review.

In the audit database, verify:

```sql
SELECT to_regclass('audit_log') AS audit_log;
```

It should not be `NULL`.

## 3. Choose an existing subscriber

Pick one subscriber you are authorized to test. Note its `subscriber_id`
locally and confirm it has:

- An active vault `pii_token` and a matching active vault record.
- An eligible plan and active subscription.
- A stored bureau report and repayment reference.
- A `cycle_day` or `next_run_date` to select the test date.

The migration preview is read-only:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"

.\.venv\Scripts\python.exe runner.py --migrate-vault --only "<subscriber-id>"
```

The preview does not prove an existing token is active. The write-migration
option modifies the vault and subscriber record; use it only if intentionally
approved. See `PII-VAULT.md` in the project for vault setup.

## 4. Start Granite with llama-server

Open PowerShell terminal 1. Enter the same local key configured as
`LLAMA_API_KEY` in `.env` when prompted:

```powershell
$key = Read-Host "Enter LLAMA API key" -AsSecureString
$env:LLAMA_API_KEY = [System.Net.NetworkCredential]::new("", $key).Password
```

Start the server:

```powershell
& "$env:USERPROFILE\Downloads\llama-b12675-bin-win-cpu-x64\llama-server.exe" `
  --model "$env:USERPROFILE\Downloads\granite-4.2-3b-Q4_K_M.gguf" `
  --host 127.0.0.1 `
  --port 8080 `
  --ctx-size 4096 `
  --api-key $env:LLAMA_API_KEY
```

Adjust the executable and model paths if yours differ. Wait until it finishes
loading and is listening. Leave this terminal open.
The downloaded model is Granite 4.2; the architecture proposes 4.1 as an
initial benchmark. Dedicate this server process to the test: other users or
clients would be included in the CPU measurements.

## 5. Check services and start the Cost Tracker

Your existing MongoDB, PostgreSQL and NATS services must be reachable.
JetStream must be enabled, with `CCQ_EVENTS` covering `ccq.events.>` and
`CCQ_DEAD` covering `ccq.dead.>`. The Cost Tracker also needs `CCQ_USAGE`
covering `ccq.usage.>` and a reachable, configured Redis. Leave llama-server
running. Have the NATS administrator create a missing stream; do not change
shared stream configuration without approval.

Open a new PowerShell terminal for the Cost Tracker. First check the local
NATS port (if NATS is remote, test its actual host and port instead):

```powershell
& "C:\Users\mide\Desktop\nats-server\nats-server.exe" `
>>   -js -p 4222 `
>>   -sd "$env:TEMP\recommendation-agent-test-nats

& "C:\Users\mide\Desktop\nats-server\nats-server.exe" `                                                                          
>>   -js -a 127.0.0.1 -p 4222 `
>>   -sd "$env:LOCALAPPDATA\CreditCliq-nats"

cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
Test-NetConnection 127.0.0.1 -Port 4222
```

`TcpTestSucceeded` should be `True`. If not, check that NATS is running and
that you are using the correct host and port. Don't start or stop shared
services without authorization.

In the same terminal, check the configured MongoDB and PostgreSQL connections.
This prints database and schema names, not credentials:

```powershell
@'
import os
import psycopg
from dotenv import load_dotenv
from pymongo import MongoClient
from cost_tracker.db import get_connection

load_dotenv(dotenv_path=".env")
for label, uri in (
    ("Main MongoDB", os.environ["MONGO_URI"]),
    ("Report MongoDB", os.getenv("REPORT_MONGO_URI") or os.environ["MONGO_URI"]),
    ("Repayment MongoDB", os.getenv("REBOUND_MONGO_URI") or os.environ["MONGO_URI"]),
):
    with MongoClient(uri, serverSelectionTimeoutMS=5000) as client:
        client.admin.command("ping")
    print(f"{label}: connected")

for label, key in (
    ("Orchestrator PostgreSQL", "ORCHESTRATOR_DATABASE_URL"),
    ("Audit PostgreSQL", "AUDIT_DATABASE_URL"),
):
    with psycopg.connect(os.environ[key], connect_timeout=5) as conn:
        database, schema = conn.execute("SELECT current_database(), current_schema()").fetchone()
    print(f"{label}: database={database}, schema={schema}")

with get_connection() as conn:
    database, schema = conn.execute("SELECT current_database(), current_schema()").fetchone()
print(f"Cost Tracker PostgreSQL: database={database}, schema={schema}")
'@ | .\.venv\Scripts\python.exe -
```

Each connection should succeed. Match the database and schema names to the
connections used for the SQL in step 2. A MongoDB ping tests connectivity, not
access to each required collection. Redact connection details if sharing an
error.

Set the same NATS address that the orchestrator and publisher will use, then
check the streams without creating or changing them:

```powershell
$env:NATS_URL = "nats://127.0.0.1:4222"
@'
import asyncio
import os
import nats
from nats.js.errors import NotFoundError

async def main():
    nc = await nats.connect(servers=os.environ["NATS_URL"], connect_timeout=3, max_reconnect_attempts=0)
    try:
        js = nc.jetstream()
        for name in ("CCQ_EVENTS", "CCQ_USAGE", "CCQ_DEAD"):
            try:
                info = await js.stream_info(name)
                print(f"{name}: subjects={info.config.subjects}")
            except NotFoundError:
                print(f"{name}: MISSING")
    finally:
        await nc.close()

asyncio.run(main())
'@ | .\.venv\Scripts\python.exe -
```

Confirm the subjects cover `ccq.events.>`, `ccq.usage.>` and `ccq.dead.>`
respectively. This check does not verify every stream configuration setting.
If a stream is missing, ask the NATS administrator to create it. If you have
explicit permission to create it on this server, the following creates **only
the named stream**, with the project's default file storage, retention and
deduplication settings. It does not update an existing stream. Replace the
name with the missing one and repeat only for other missing streams:

```powershell
$env:STREAM_TO_CREATE = "CCQ_USAGE"
@'
import asyncio
import os
import nats
from event_bus.event_bus import BusConfig, stream_configs

async def main():
    name = os.environ["STREAM_TO_CREATE"]
    if name not in ("CCQ_EVENTS", "CCQ_USAGE", "CCQ_DEAD"):
        raise ValueError("Choose CCQ_EVENTS, CCQ_USAGE, or CCQ_DEAD")
    config = next(item for item in stream_configs(BusConfig()) if item.name == name)
    nc = await nats.connect(servers=os.environ["NATS_URL"], connect_timeout=3, max_reconnect_attempts=0)
    try:
        await nc.jetstream().add_stream(config)
        print(f"{name} created")
    finally:
        await nc.close()

asyncio.run(main())
'@ | .\.venv\Scripts\python.exe -
```

If creation fails because the stream exists or subjects overlap, do not delete
or reconfigure streams; consult the administrator. Re-run the read-only
stream check above. The existing-data test uses its own NATS subject and
consumer; its worker checks the event stream rather than updating streams.

Check Redis using the configured connection without writing a key:

```powershell
.\.venv\Scripts\python.exe -c "from cost_tracker.redis_client import get_redis; r = get_redis(); print('Redis ping:', r.ping()); r.close()"
```

Expect `Redis ping: True`. Once the databases from step 2 and Redis are
available, start the Cost Tracker in this terminal:

```powershell
$env:COST_TRACKER_EXISTING_STREAMS = "1"
.\.venv\Scripts\python.exe -m cost_tracker.run_worker
```

Wait for `Cost Tracker ready` and leave it running.
The exchange rate is required by the worker even though the local Granite
placeholder rate is in naira. This mode checks the existing usage and dead
letter streams without updating them. When a new receipt is processed, its
terminal prints `Cost receipt recorded successfully.` An already-recorded
receipt instead reports that its counters were checked. The worker continues
waiting for more receipts after either message.

## 6. Start the orchestrator worker

Open another PowerShell terminal, separate from llama-server and Cost Tracker:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"

$env:NATS_URL = "nats://127.0.0.1:4222"
$env:ORCHESTRATOR_MODEL_BACKEND = "local-gateway-existing"
$env:ORCHESTRATOR_UNPROTECTED_DATA_TEST = "1"
$env:ORCHESTRATOR_USE_VAULT = "1"
$env:ORCHESTRATOR_DRY_RUN = "1"
$env:ORCHESTRATOR_AUTO_PUBLISH = "0"
$env:ORCHESTRATOR_TEST_SUBSCRIBER_IDS = "<subscriber-id>"
```

To test the Phase 1 Manager, enable draft storage before starting the worker:

```powershell
$env:ORCHESTRATOR_SAVE_DRAFTS = "1"
```

Leave it unset or set it to `0` to keep the original no-draft dry run. This
option requires the existing-data gateway mode and still forbids publishing.

Although llama-server is running in its own terminal, it has a process ID.
In the orchestrator terminal, list it:

```powershell
Get-Process -Name "llama-server" | Select-Object Id, ProcessName
```

Use the number shown under `Id` in the next command. For example, if it is
`12345`, enter:

```powershell
$env:ORCHESTRATOR_LLAMA_PID = "12345"
```

Use your actual ID, not `12345`. Replace the subscriber placeholder above as
well. If the process isn't listed, confirm llama-server is running. If there
are multiple server processes, identify the dedicated process actually serving
this test before setting the ID. If the server restarts, update its process ID
and restart the worker. To display the generated draft in this terminal,
optionally set:

```powershell
$env:ORCHESTRATOR_SHOW_EXISTING_DRAFT = "1"
```

The preview contains credit facts and may remain in terminal logs. Keep it
private.

Start the worker:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_worker
```

Wait for `Worker ready` and leave this terminal open. The gateway runs inside
the worker; the separate gateway HTTP server is not required.

## 7. Send a test request

Open another PowerShell terminal, separate from the running workers:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"

$env:NATS_URL = "nats://127.0.0.1:4222"
$env:ORCHESTRATOR_UNPROTECTED_DATA_TEST = "1"
```

Before publishing, check that this terminal can reach the same local NATS
server. Use the actual host and port if it is remote:

```powershell
Test-NetConnection 127.0.0.1 -Port 4222
```

Proceed only if `TcpTestSucceeded` is `True`. Choose a date that matches the
subscriber's cycle. For example, for `cycle_day` 20:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_gateway_test --existing --date 2026-09-20
```

Replace the date with one appropriate for the selected subscriber: when
`cycle_day` is present the day must match, capped at the month's last day;
otherwise use `next_run_date`. Keep the printed run ID. If the publisher times
out, stop it with Ctrl+C, recheck `NATS_URL` in this terminal and ensure NATS
is reachable before retrying.

## 8. Check the result

In the worker terminal, look for the run starting and finishing. If preview is
enabled and a trigger fires:

- `"origin": "model"` means Granite generated the draft.
- `"review_verdict": "pass"` means the shadow reviewer passed it.

A template draft or an unavailable/skipped reviewer is not a successful
model-and-reviewer result.

Results can contain credit facts and subscriber tokens. Keep them private and
remove identifiers and connection details before sharing output.

### A. Check whether a subscriber was selected

In DBeaver, connect to the **orchestrator database and schema** used by the
worker. Replace `<run-id>` in each query below with the ID printed by the
publisher:

```sql
SELECT run_id, run_date, status, due_count, skipped_count
FROM orchestrator_runs
WHERE run_id = '<run-id>';
```

| Result | Meaning |
|---|---|
| No row | Check the run ID, worker logs, NATS address, and database and schema. Publishing does not itself mean the worker completed the run. |
| `due_count = 0` | No subscriber was selected for processing. The run can still be `COMPLETED` and llama-server will not be called for a subscriber. |
| `due_count > 0` | The number of subscribers selected for processing; inspect their results below. |
| `skipped_count > 0` | Selected subscriber runs were skipped or failed; check the subscriber results and reasons. |
| `status = COMPLETED` | Processing finished without a failed subscriber run; this does not prove a trigger fired or the model and reviewer succeeded. |
| `status = FAILED` | The run failed; inspect subscriber reasons and worker logs. |

`skipped_count` counts skipped or failed **selected subscriber runs**, not
every subscriber excluded during initial selection. If `due_count` is zero,
check the decision log below for selection skips. If it is also empty, the
selected subscriber may simply not be due on the chosen date: check the
configured ID and `cycle_day` or `next_run_date` from step 7.

### B. Inspect each selected subscriber

```sql
SELECT status, reason, jsonb_pretty(result) AS result
FROM orchestrator_subscriber_runs
WHERE run_id = '<run-id>';
```

Each row is one selected subscriber. `reason` describes a failed subscriber
run; for non-error outcomes, look inside `result.reasons` instead.
`result` can be `NULL` if processing failed before producing a result.

| Result field | Meaning |
|---|---|
| Subscriber `status = SKIPPED` | Evaluation was skipped, suppressed, or had no trigger; inspect `result.outcome` and `result.reasons`. |
| Subscriber `status = FAILED` | Processing failed; inspect `reason`, `result.reasons` if present, and the worker logs. |
| `outcome: NO_TRIGGER` | Facts were evaluated, but no trigger fired, so no recommendation was generated. |
| `outcome: SUPPRESSED` | Triggers fired, but sending limits blocked them; inspect `suppressed` and `reasons`. |
| `outcome: SKIPPED` | Evaluation could not proceed; `reasons` explains where it stopped. |
| `outcome: ERROR` | Processing encountered an error; inspect `reasons` and the worker logs. |
| `outcome: SENT` with `DRY_RUN_NOTHING_SAVED` | The dry-run path finished writing the recommendation; despite the name, nothing was saved or sent. |
| `outcome: DRAFTED` with `DRAFTS_SAVED_NOT_PUBLISHED` | The optional Manager saved drafts for review; they were not published. |
| `triggers_fired` | Rules that matched the subscriber's facts. |
| `triggers_sent` | Triggers processed by the non-draft-storage path; in this dry run, this does **not** mean delivery. |
| `triggers_drafted` | Triggers saved to the optional Manager draft store. |
| `notes` containing `REVIEW:<trigger>:pass` | The shadow reviewer passed that trigger's draft. `reject`, `unavailable`, or `skipped` is not a successful pass. |
| `used_template: true` | The result was flagged for review; it can reflect template fallback or a review flag, so do not treat it alone as proof of the draft's origin. |

For model origin, use the worker preview or, if draft storage was enabled, the
stored draft's `reviewed` JSON below. An empty `triggers_fired` or a skip before
the writer explains why the model may not have been called.

### C. Inspect decisions, including selection skips

```sql
SELECT jsonb_pretty(decision) AS decision
FROM orchestrator_decision_log
WHERE run_id = '<run-id>';
```

This includes decisions for processed subscribers and recorded initial
selection skips. Check `outcome`, `reasons`, `triggers_fired`, `suppressed`
and `notes`. A subscriber who is **not due** is not checked and normally has
no decision row. If there are no rows, compare the ID, date and database with
the run query; an empty decision log does not prove a model call occurred.

### D. Check optional saved drafts

If `ORCHESTRATOR_SAVE_DRAFTS=1` was set before the worker started, check the
Manager in the orchestrator database:

```sql
SELECT draft_id, cycle_date, subscriber_token, trigger_code, status, revision,
       review_stale, reviewed->'review'->>'verdict' AS shadow_verdict
FROM recommendation_drafts
WHERE run_id = '<run-id>';
```

`draft` means awaiting local review; `approved` is local approval, not delivery;
`discarded` is not available for approval. `shadow_verdict` records the
reviewer's result and `review_stale` indicates whether later edits made that
review stale. An empty result is expected if draft storage was not enabled, or
if processing produced no saved draft.

To see the stored model origin and full review for a saved draft:

```sql
SELECT draft_id, reviewed->'draft'->>'origin' AS origin,
       jsonb_pretty(reviewed->'review') AS review
FROM recommendation_drafts
WHERE run_id = '<run-id>';
```

`origin = model` and a reviewer `pass` demonstrate a model-generated draft and
a successful shadow review for that saved draft. A template or reviewer
`reject`, `unavailable`, or `skipped` does not. Shadow review does not
automatically block approval.

For private local review, in a separate terminal with the same database
settings in `.env` or its environment, run:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
$env:RECOMMENDATION_MANAGER_LOCAL_ADMIN = "1"
.\.venv\Scripts\python.exe -m recommendation_manager list
```

Copy a `draft_id` from the output and inspect it (replace the example value):

```powershell
$draftId = "replace-with-draft-id"
.\.venv\Scripts\python.exe -m recommendation_manager show $draftId
```

After reviewing, approve using the current revision shown by `show`; this
example uses revision `0`:

```powershell
.\.venv\Scripts\python.exe -m recommendation_manager approve $draftId --actor admin_dev --revision 0
.\.venv\Scripts\python.exe -m recommendation_manager show $draftId
```

Confirm that the status is `approved`. If the revision differs, replace `0`
with the current value. The CLI is
unauthenticated and can display credit facts; use it only on a trusted
development machine. Approval is recorded locally and **does not deliver or
publish**. A rejected or unavailable shadow review does not automatically
block local approval, so inspect it before deciding. Two review cycles and
auto-publishing are not automatically enforced. See
`recommendation_manager\README.md` for editing, discarding, audit behavior and
limitations.

In the orchestrator database, verify the recorded decision and event:

```sql
SELECT d.draft_id, d.status, d.revision, e.action, e.actor, e.occurred_at
FROM recommendation_drafts d
JOIN recommendation_draft_events e ON e.draft_id = d.draft_id
WHERE d.run_id = '<run-id>'
ORDER BY e.occurred_at;
```

### E. Check model calls and cost receipts

Check model attempts and their CPU measurements in the orchestrator database:

```sql
SELECT event_id, agent, model, ok, reason, input_tokens, output_tokens,
       elapsed_seconds, cpu_seconds
FROM model_usage
WHERE run_id = '<run-id>'
ORDER BY occurred_at;
```

`agent` distinguishes the writer from the reviewer. `ok` and `reason` describe
the gateway attempt; a successful gateway call alone does not prove the
agent accepted the answer or that the reviewer passed it. `cpu_seconds = NULL`
means no CPU measurement was available, so no cost receipt was created for
that attempt. An empty result can mean no call was made **or** metering failed;
check the decision and worker warnings.

Check this run's pending receipt count in the orchestrator database:

```sql
SELECT count(*) AS pending_receipts
FROM model_usage_outbox o
JOIN model_usage m ON m.event_id = o.event_id
WHERE m.run_id = '<run-id>' AND o.delivered_at IS NULL;
```

`pending_receipts > 0` means saved receipts have not yet been published to
NATS. A count of zero does not prove a ledger entry exists: no receipt may
have been created, or it may have been published but not yet processed.

In the Cost Tracker database, query the priced ledger:

```sql
SELECT event_id, run_id, subscriber_ref, plan, agent, item, quantity, unit, cost_ngn
FROM cost_ledger
WHERE run_id = '<run-id>'
ORDER BY occurred_at;
```

Each local model attempt with a CPU measurement should have a corresponding
ledger row. If not, check the outbox, the Cost Tracker terminal, and
`bad_receipts` in the Cost Tracker database.

To inspect rejected receipts in the Cost Tracker database:

```sql
SELECT received_at, event_id, error
FROM bad_receipts
ORDER BY received_at DESC
LIMIT 20;
```

These are the most recent rejected receipts across runs, not necessarily
receipts for this run. Compare event IDs with `model_usage` and avoid sharing
the output.

### F. Check audit events

In the audit database, check model tool calls and the run outcome:

```sql
SELECT at, actor, action, outcome, subject, details
FROM audit_log
WHERE run_id = '<run-id>'
ORDER BY seq;
```

Look for `model_gateway` actions and `run_finished`. Workflow audit and model
usage are best-effort in this development test, so missing audit rows do not
prove that no work occurred. Check the worker warnings as well.

An empty model-usage result can mean no model was called. Check the worker
terminal for missing measurement, CPU, receipt or audit warnings: the dry run
continues on these failures, and a measurement not saved to PostgreSQL cannot
be replayed. Saved outbox receipts are retried. Existing vault access remains
fail-closed if its audit write fails.

The Granite CPU rate is a **placeholder**; the ledger shows test estimates,
not actual costs. CPU is measured for the whole server process between request
boundaries, so unrelated work or server work continuing after a timeout may
make attribution inaccurate. Already-stored bureau reports are not new paid
pulls. Earlier measurements without CPU time cannot be priced accurately;
use a new run to test the ledger. Budget enforcement remains disabled.

Results can contain credit facts; keep them private. A completed run can still
have no model call if the subscriber is not due, data is missing, no trigger
fires or recommendation history suppresses it. Check `outcome`, `reasons`,
`triggers_fired` and `notes`.

## 9. Stop after testing

Press Ctrl+C in the worker terminal. Stop llama-server with Ctrl+C in its
terminal. In the Cost Tracker terminal, press Ctrl+C once and wait for
`Cost Tracker stopped`; a second interrupt can force shutdown before cleanup.
Do not stop shared services other people need. An undelivered outbox receipt
remains available when the orchestrator worker restarts; unacknowledged
JetStream receipts can be redelivered.

## Optional: exercise each agent playbook with synthetic events

The synthetic `local-gateway` worker can route a test event to Recommendation,
Identity Guardian, Income Insight, or Concierge. This uses synthetic facts and
the Concierge's built-in fixtures; it does not read a subscriber, save a
recommendation, or publish a response. It still needs the dedicated test NATS
server, test PostgreSQL database, and local model setup from the orchestrator
README. Start the worker with `ORCHESTRATOR_MODEL_BACKEND=local-gateway`,
`ORCHESTRATOR_SYNTHETIC_DATA=1`, `ORCHESTRATOR_DRY_RUN=1`, and
`ORCHESTRATOR_AUTO_PUBLISH=0`. Set
`ORCHESTRATOR_AGENT_PLAYBOOK_TESTS=1` in the worker terminal to enable the
agent-event consumer, then run one or more commands in another terminal:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent recommendation
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent identity_guardian
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent income_insight
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent concierge
```

`ORCHESTRATOR_TEST_NATS_URL` must be the dedicated synthetic NATS server, not a
shared or production server. Inspect `orchestrator_runs` and
`orchestrator_subscriber_runs` using the `agent:<name>` trigger and printed run
IDs. Results may contain the synthetic facts and draft; keep them local.
Successful synthetic routing does not establish that production data sources,
consent, entitlements, scoped MCP authorization, policy controls, or budget
enforcement are ready.

To test the subscriber-to-agent adapters instead of passing sample facts directly
in the event, add `--subscriber` to any command above. This selects the built-in
synthetic subscriber and derives the agent's facts from that record. See
`orchestrator\README.md` for the supported data and missing-source behavior.

The new audit and metering integration has not yet been verified end to end
against the live services. Remove credentials, subscriber IDs and personal
data before sharing errors.
