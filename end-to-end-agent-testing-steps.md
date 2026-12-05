# End-to-end testing: Concierge and agent playbooks

This guide tests the **synthetic-only** agent workflows, separately from the
[existing-data recommendation test](./end-to-end-testing-steps.md). It covers
Recommendation, Identity Guardian, Income Insight, Concierge and Repayment
Coach, including their reviewers. An optional section tests the interactive
Concierge chat.

The flow is:

1. A publisher sends a synthetic request to a dedicated NATS JetStream server.
2. The orchestrator records the run in a test PostgreSQL database.
3. The selected agent and its independent reviewer use the local model gateway
   and llama-server. Repayment pause proposals do not call a model.
4. The result remains in the test database. Nothing is delivered to a
   subscriber or saved to the Recommendation Manager.

**Use only dedicated test resources and synthetic data.** The worker and
publisher can create or update JetStream streams. The worker also initializes
MongoDB-backed components, and PostgreSQL stores run results. The chat test
writes encrypted sessions to MongoDB and an encrypted cache to Redis. Do not
point these tests at shared or production resources, and do not enter real
subscriber data.

These are development test paths, not production integrations. Real event
sources, subscriber authentication, consent, scoped authorization, policy and
budget enforcement are not implemented here. Connection-string comparisons
cannot detect all aliases of the same service; confirm isolation yourself.

Commands assume Windows PowerShell, this project root, and the project's
`.venv`. Each terminal has separate environment variables. Never paste secrets,
connection strings or real subscriber data into chat or logs.

## 1. Prepare dedicated test services

Have the following ready before proceeding:

| Service | Test requirement |
|---|---|
| llama-server | Local server with the chosen GGUF model and API key, listening on `127.0.0.1:8080` |
| NATS | Dedicated server with JetStream enabled; this guide uses `127.0.0.1:5222` |
| PostgreSQL | Dedicated test database, separate from the existing orchestrator database |
| MongoDB | Dedicated test database; no real subscribers, reports or repayment records |
| Redis | Dedicated test instance or isolated test database, only for the optional chat |

Use the actual dedicated NATS address and port throughout if different.
`5222` is an example, not the existing-data guide's `4222`.
Do not start, stop, reconfigure or reuse a shared service without approval.

Check that your virtual environment contains the dependencies:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
.\.venv\Scripts\python.exe -c "import nats, psycopg, pymongo, redis, jsonschema; print('Dependencies available')"
```

If a dependency is missing, install the project's requirements in the virtual
environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Prepare the test PostgreSQL schema

In DBeaver, connect to the **dedicated test PostgreSQL database**, review and
run [orchestrator/schema.sql](./orchestrator/schema.sql). Do not apply it to a
shared database as part of this test.

Verify the tables in the same database and schema that the worker will use:

```sql
SELECT current_database() AS database_name, current_schema() AS schema_name,
       to_regclass('orchestrator_runs') AS runs,
       to_regclass('orchestrator_subscriber_runs') AS subscriber_runs,
       to_regclass('orchestrator_checkpoints') AS checkpoints,
       to_regclass('orchestrator_stop_switches') AS stop_switches;
```

The four table columns should not be `NULL`. Applying the schema creates
tables and indexes; review it before running it.

## 3. Start and check llama-server

In a dedicated terminal, start your existing llama-server with its model and
API key, as in section 4 of the
[existing-data guide](./end-to-end-testing-steps.md). It must listen on
`127.0.0.1:8080`. Wait for the model to finish loading and leave that terminal
open.

The worker embeds the model gateway and calls this local server directly.
There is **no need to start the separate gateway HTTP server**, Cost Tracker,
or a vault for the tests in this guide. The local model and reviewer may take
time to respond, and model output can fail validation.

## 4. Configure and start the agent worker

Open a **new PowerShell terminal** at the project root. The following settings
explicitly route all of the worker's MongoDB inputs and outputs to the test
database, even if the root `.env` contains other report or repayment settings.
Replace the example NATS address only with your dedicated test server.

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"

$env:ORCHESTRATOR_MODEL_BACKEND = "local-gateway"
$env:ORCHESTRATOR_SYNTHETIC_DATA = "1"
$env:ORCHESTRATOR_AGENT_PLAYBOOK_TESTS = "1"
$env:ORCHESTRATOR_DRY_RUN = "1"
$env:ORCHESTRATOR_AUTO_PUBLISH = "0"
$env:ORCHESTRATOR_USE_VAULT = "0"
$env:ORCHESTRATOR_SAVE_DRAFTS = "0"
$env:ORCHESTRATOR_TEST_SUBSCRIBER_IDS = "SYNTHETIC-AGENT-1"
$env:ORCHESTRATOR_TEST_NATS_URL = "nats://127.0.0.1:5222"

$env:MONGO_DB = "agent_workflow_test"
$env:REPORT_MONGO_DB = $env:MONGO_DB
$env:REBOUND_MONGO_DB = $env:MONGO_DB
$env:SUBSCRIBERS_COLLECTION = "synthetic_subscribers"
$env:REPORT_SOURCE_COLLECTION = "synthetic_reports"
$env:REBOUND_COLLECTION = "synthetic_repayments"
$env:RUNNER_SNAPSHOTS = "synthetic_regular_snapshots"
$env:RUNNER_DECISION_LOG = "synthetic_regular_decisions"
$env:RUNNER_RECOMMENDATIONS = "synthetic_recommendations"
$env:ORCHESTRATOR_TEST_SNAPSHOTS_COLLECTION = "synthetic_gateway_snapshots"
$env:ORCHESTRATOR_TEST_DECISION_COLLECTION = "synthetic_gateway_decisions"
```

The worker requires a MongoDB connection and synthetic collection names even
though the playbook events below use built-in fixtures. No subscriber migration
or vault token setup is required. The test subscriber ID above is a synthetic
configuration value; the playbook publisher uses its own fixed synthetic token.

Set the following secrets in **this worker terminal** using secure prompts. Use
the test MongoDB and PostgreSQL URLs, and the same key used by llama-server:

```powershell
$secret = Read-Host "Dedicated test MongoDB URI" -AsSecureString
$env:MONGO_URI = [System.Net.NetworkCredential]::new("", $secret).Password
$env:REPORT_MONGO_URI = $env:MONGO_URI
$env:REBOUND_MONGO_URI = $env:MONGO_URI

$secret = Read-Host "Dedicated test PostgreSQL URL" -AsSecureString
$env:ORCHESTRATOR_TEST_DATABASE_URL = [System.Net.NetworkCredential]::new("", $secret).Password

$secret = Read-Host "llama-server API key" -AsSecureString
$env:LLAMA_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret
```

If using a different model label, set `ORCHESTRATOR_LOCAL_MODEL` to its exact
label before starting the worker. Otherwise the default is
`granite-4.2-3b-Q4_K_M`.

Check the local NATS port, MongoDB, PostgreSQL and model without printing
credentials:

```powershell
Test-NetConnection 127.0.0.1 -Port 5222
@'
import os
import psycopg
from pymongo import MongoClient
from local_inference.client import LocalLLMClient

with MongoClient(os.environ["MONGO_URI"], serverSelectionTimeoutMS=5000) as client:
    client.admin.command("ping")
print("Test MongoDB: connected")

with psycopg.connect(os.environ["ORCHESTRATOR_TEST_DATABASE_URL"], connect_timeout=5) as conn:
    database, schema = conn.execute("SELECT current_database(), current_schema()").fetchone()
print(f"Test PostgreSQL: database={database}, schema={schema}")

LocalLLMClient("http://127.0.0.1:8080", api_key=os.environ["LLAMA_API_KEY"], direct=True).check_ready()
print("Local model: ready and API key accepted")
'@ | .\.venv\Scripts\python.exe -
```

`TcpTestSucceeded` must be `True`. If NATS is remote, test its actual host and
port instead. Confirm that the PostgreSQL database and schema match step 2.
The model check is readiness/authentication, not proof that generated answers
will pass validation. Redact connection details if sharing an error.

Start the worker:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run_worker
```

Wait for `Worker ready` with `backend=local-gateway` and
`agent_playbooks=True`. Leave this terminal open. The worker uses the dedicated
agent-test subject; the existing-data worker and its subject are separate.

## 5. Publish agent requests

Open a **third PowerShell terminal**. Use the same dedicated NATS address as
the worker:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
$env:ORCHESTRATOR_SYNTHETIC_DATA = "1"
$env:ORCHESTRATOR_AGENT_PLAYBOOK_TESTS = "1"
$env:ORCHESTRATOR_TEST_NATS_URL = "nats://127.0.0.1:5222"
Test-NetConnection 127.0.0.1 -Port 5222
```

Proceed only if the connection succeeds. Publish requests one at a time,
keeping the printed `run_id` for each. Wait for the worker to finish one
before sending the next if you want to follow the logs easily.

### A. Recommendation and reviewer

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent recommendation --subscriber
```

The built-in subscriber has a CRC score drop from 640 to 618. The adapter
evaluates triggers and sending limits before the agent writes. `NO_TRIGGER`
means no writing was needed, not that the model succeeded.

### B. Identity Guardian and reviewer

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent identity_guardian --subscriber
```

The adapter compares synthetic item histories and supplies facts about a new
loan item. Guardian can require human review even when the reviewer passes.

### C. Income Insight and reviewer

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent income_insight --subscriber
```

The adapter maps a built-in synthetic income payload into the agent's facts.

### D. Concierge and reviewer

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent concierge --subscriber
```

This sends the default synthetic question, `Why did my score drop?`, through
the subscriber adapter. It is a single playbook event, not an interactive chat.
For interactive questions, use section 7.

### E. Repayment Coach and reviewer

```powershell
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --subscriber --repayment-event reminder
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --subscriber --repayment-event failed
.\.venv\Scripts\python.exe -m orchestrator.publish_agent_test --agent repayment_coach --subscriber --repayment-event pause
```

Reminder and failed-payment requests use the coach's **fixed synthetic**
schedule and collection log and invoke the writer and reviewer. The pause
request returns a synthetic proposal with `status: input_required`; it does not
call the model, change a mandate, or implement durable confirmation.

Omitting `--subscriber` tests the publisher's direct sample requests instead
of the built-in subscriber adapters. Repayment Coach still uses its fixed
synthetic fixtures. Do not change the test publisher to use real tokens.

## 6. Inspect results in DBeaver

Look in the worker terminal for `Agent test started` and `Agent test finished`
with the matching run ID. A printed publisher ID confirms publication, not
completion; allow time for the model calls.

Connect DBeaver to the **same test PostgreSQL database and schema** as the
worker. Replace `<run-id>` with the printed ID:

```sql
SELECT run_id, trigger, status, due_count, skipped_count
FROM orchestrator_runs
WHERE run_id = '<run-id>';
```

```sql
SELECT status, reason, jsonb_pretty(result) AS result
FROM orchestrator_subscriber_runs
WHERE run_id = '<run-id>';
```

Interpret the result:

| Result | Meaning |
|---|---|
| Run `COMPLETED` | Orchestration finished; it does **not** prove that the writer and reviewer succeeded. |
| `outcome: NO_TRIGGER` | No agent message was needed for that request. |
| `draft.origin: model` or Concierge `reply.origin: model` | A model-generated draft or answer was accepted by the agent's checks. |
| `origin: template` | A fallback was used; this does not demonstrate a successful model response. |
| `review.verdict: pass` | The independent reviewer passed that draft; inspect `needs_human` too. |
| `review.verdict: reject` or `unavailable` | The result requires human review in enforce mode. |
| `review.verdict: skipped` | No model review occurred, for example on a template or a pause proposal. |
| `needs_human: true` | The result is held for a person; Guardian may be held even after a pass. |

For subscriber-adapter requests, Recommendation, Guardian and Income results
are inside `results` arrays. Concierge returns `reply` and `review` at the
top level. Repayment returns `draft` and `review` at the top level; its draft
does not have an `origin` field. For a pause, inspect
`draft.kind: pause_proposal` and `draft.status: input_required` instead.

The playbook gateway's usage events remain in memory and are not delivered to
the Cost Tracker. These results do not prove delivery, production access
controls, or live collection-log integration.

## 7. Optional: interactive synthetic Concierge chat

This is a separate local API and CLI, not the NATS playbook event. It uses the
same local llama-server and a dedicated test PostgreSQL database, plus a
separate test MongoDB database and test Redis instance/database. It stores
encrypted synthetic conversation turns in MongoDB and a short-lived encrypted
cache in Redis. Do not enter real subscriber facts.

### Start the chat API

Open a **new PowerShell terminal** at the project root. Use your isolated
test URLs, the same llama-server key, a test chat API key of at least 32
characters, and a persistent URL-safe base64 encryption key encoding exactly
32 random bytes. Generate and store the keys through your approved secrets
manager; do not print or share them.

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
$env:CHAT_SYNTHETIC_MODE = "1"
$env:ORCHESTRATOR_SYNTHETIC_DATA = "1"
$env:ORCHESTRATOR_MODEL_BACKEND = "local-gateway"
$env:CHAT_TEST_MONGO_DB = "agent_workflow_chat_test"
$env:CHAT_PORT = "8091"

$secret = Read-Host "Dedicated test PostgreSQL URL" -AsSecureString
$env:ORCHESTRATOR_TEST_DATABASE_URL = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "Dedicated test MongoDB URI" -AsSecureString
$env:CHAT_TEST_MONGO_URI = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "Dedicated test Redis URL" -AsSecureString
$env:CHAT_TEST_REDIS_URL = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "llama-server API key" -AsSecureString
$env:LLAMA_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "Test chat API key" -AsSecureString
$env:CHAT_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
$secret = Read-Host "Test chat encryption key" -AsSecureString
$env:CHAT_ENCRYPTION_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret

.\.venv\Scripts\python.exe -m orchestrator.chat_api
```

Wait for `Synthetic Concierge chat API ready` and leave this terminal open.
Startup checks MongoDB, Redis, PostgreSQL tables and the local model. If using a
non-default model label, also set `ORCHESTRATOR_LOCAL_MODEL` before starting
the API. The chat
MongoDB name must differ from the main `MONGO_DB` setting. Retain the same
encryption key to resume existing synthetic sessions. Use one API server
process; concurrent API processes sharing sessions are not supported.

### Start the chat CLI

In another terminal:

```powershell
cd "C:\Users\mide\Desktop\recommend-random\V1-random\recommendation-engine"
$env:CHAT_PORT = "8091"
$secret = Read-Host "Same test chat API key" -AsSecureString
$env:CHAT_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
Remove-Variable secret
.\.venv\Scripts\python.exe -m orchestrator.chat_cli
```

Try these questions one at a time:

```text
What's my CRC score?
Why did my score drop?
When is my next repayment?
```

The CLI displays the answer, reviewer verdict, `needs_human` and run ID. A
blocked or unavailable review returns a human-review message instead of the
model answer. A template or refusal may have `review=skipped`. The API
response also includes `origin`; the CLI does not print it. PostgreSQL stores
run metadata for chat turns, not the full question or answer.

Type `/quit` to exit. To resume a synthetic session later, keep its session ID
and run `.\.venv\Scripts\python.exe -m orchestrator.chat_cli --session <session-id>`
with the same API and encryption-key configuration.

## 8. Troubleshooting and stopping

- **NATS connection refused:** check the dedicated host and port, JetStream,
  and that the server is running. Stop a retrying publisher with Ctrl+C and
  correct the address; do not reconfigure a shared server.
- **Worker cannot start:** check the synthetic flags, separate test URLs,
  distinct collection names, MongoDB connectivity, PostgreSQL schema, and
  llama-server readiness/key. If `.env` contains report or repayment settings,
  explicitly override them as shown in step 4.
- **Publisher printed an ID but no run appears:** confirm the worker is ready
  with `agent_playbooks=True`, both terminals use the same test NATS server,
  and DBeaver uses the worker's test PostgreSQL database and schema.
- **Run failed:** inspect the subscriber row's `reason` and the worker logs.
  Repayment model or message-validation failures fail the run rather than
  generating a substitute. Do not share sensitive logs or connection details.
- **Completed but no model/reviewer success:** inspect the detailed result,
  not just the run status. A template, skipped review, unavailable reviewer,
  `NO_TRIGGER`, or pause proposal is not evidence of a successful model and
  reviewer pair.
- **Chat cannot start or connect:** verify the API terminal's startup message,
  dedicated PostgreSQL/MongoDB/Redis services, API keys, and `CHAT_PORT` in
  both terminals. A wrong API key receives `401`.

When finished, stop only the worker, chat API and llama-server processes you
started for this test with Ctrl+C in their own terminals. Leave shared services
alone. Test runs, streams and encrypted chat sessions persist in the dedicated
services; follow your approved test-data retention process rather than deleting
shared resources.
