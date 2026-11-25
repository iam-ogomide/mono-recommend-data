# End-to-end testing steps

This is a development dry run using existing data and services. Consent and
policy controls are not yet implemented. It can write audit entries, PostgreSQL
run records and MongoDB snapshots, including replacing a snapshot for the same
subscriber, bureau and date. It does not save or publish recommendations.

## 1. Check your `.env`

Confirm these settings are configured locally:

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

Report and repayment settings can use the existing `REPORT_*` and `REBOUND_*`
values, or fall back to the main MongoDB connection. Do not share keys or
connection strings. Do not replace existing vault keys: they are needed to
decrypt existing tokens.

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

Check that the tables are visible:

```sql
SELECT
    to_regclass('orchestrator_runs') AS runs,
    to_regclass('orchestrator_subscriber_runs') AS subscriber_runs,
    to_regclass('orchestrator_checkpoints') AS checkpoints,
    to_regclass('orchestrator_stop_switches') AS stop_switches,
    to_regclass('orchestrator_decision_log') AS decision_log;
```

None should be `NULL`. DBeaver must use the same database and schema as the
worker.

In the database referenced by `AUDIT_DATABASE_URL`, the vault also needs the
audit schema. If it is not already set up, have the database administrator
review and run `audit_logs\audit_schema.sql`. It creates functions and triggers
and replaces existing triggers with those names; do not rerun it on a shared
database without review.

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

Wait until it finishes loading and is listening. Leave the terminal open.
The downloaded model is Granite 4.2; the architecture proposes 4.1 as an
initial benchmark.

## 5. Ensure your existing services are running

Your existing MongoDB, PostgreSQL and NATS services must be reachable.
JetStream must be enabled, with `CCQ_EVENTS` covering `ccq.events.>` and
`CCQ_DEAD` covering `ccq.dead.>`. Leave llama-server running.

The test uses a separate NATS subject and consumer on the existing server. It
checks for the event stream rather than changing stream configuration.

## 6. Start the orchestrator worker

Open PowerShell terminal 2:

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

Replace the subscriber placeholder locally. To display the generated draft in
this terminal, optionally set:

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

Open PowerShell terminal 3:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"

$env:NATS_URL = "nats://127.0.0.1:4222"
$env:ORCHESTRATOR_UNPROTECTED_DATA_TEST = "1"
```

Choose a date that matches the subscriber's cycle. For example, for
`cycle_day` 20:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_gateway_test --existing --date 2026-11-20
```

Replace the date with one appropriate for the selected subscriber. Keep the
printed run ID.

## 8. Check the result

In the worker terminal, look for the run starting and finishing. If preview is
enabled and a trigger fires:

- `"origin": "model"` means Granite generated the draft.
- `"review_verdict": "pass"` means the shadow reviewer passed it.

A template draft or an unavailable/skipped reviewer is not a successful
model-and-reviewer result.

In DBeaver, connect to the orchestrator database and replace `<run-id>` with the
printed run ID:

```sql
SELECT run_id, run_date, status, due_count, skipped_count
FROM orchestrator_runs
WHERE run_id = '<run-id>';
```

```sql
SELECT status, reason, result
FROM orchestrator_subscriber_runs
WHERE run_id = '<run-id>';
```

```sql
SELECT decision
FROM orchestrator_decision_log
WHERE run_id = '<run-id>';
```

Results can contain credit facts; keep them private. A completed run can still
have no model call if the subscriber is not due, data is missing, no trigger
fires or recommendation history suppresses it. Check `outcome`, `reasons`,
`triggers_fired` and `notes`.

## 9. Stop after testing

Press Ctrl+C in the worker terminal. Stop llama-server with Ctrl+C in its
terminal when finished; do not stop shared services other people need.

The path passed focused tests with fakes but has not yet been verified end to
end against the live NATS server and databases. Remove credentials, subscriber
IDs and personal data before sharing errors.
