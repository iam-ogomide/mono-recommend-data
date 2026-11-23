# Orchestrator MVP

The Orchestrator is a durable control layer around the existing recommendation
pipeline. It does not call a model or hold PII.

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
- Retry explicitly marked transient failures
- Pause or cancel runs
- Keep reruns idempotent by run ID

## Worker progress

The NATS worker prints startup, run and subscriber progress, failures, retries,
and dead-letter events to the terminal. Subscriber identifiers, exception
messages, connection strings, and record contents are not included in these
progress logs. Run and subscriber status remain available in PostgreSQL.
Press Ctrl+C once to stop the worker and wait for it to close its connections.

## PostgreSQL setup

Apply `orchestrator/schema.sql` to the shared orchestrator database.

```python

## NATS worker

Set `NATS_URL` and `ORCHESTRATOR_DATABASE_URL`, then publish or consume run
requests through JetStream:

```powershell
$env:NATS_URL = "nats://localhost:4222"
$env:ORCHESTRATOR_DATABASE_URL = "postgresql://..."
python -m orchestrator.run_worker
```python

NATS worker defaults to dry-run and never publishes recommendations. Set
`ORCHESTRATOR_DRY_RUN=0` to save recommendations. Set
`ORCHESTRATOR_AUTO_PUBLISH=1` only after human approval is configured.python

## Redis and recovery

When `REDIS_HOST` and `REDIS_PASSWORD` are configured, the worker uses Redis
to prevent duplicate subscriber processing within a run. Redis locks expire
after 15 minutes and PostgreSQL remains the source of truth.

Call `service.reconcile(run_id)` after a worker restart to return interrupted
`RUNNING` subscriber work to a retryable state.python
import psycopg
from orchestrator import OrchestratorService, PostgresOrchestratorStore

store = PostgresOrchestratorStore(
    lambda: psycopg.connect("postgresql://user:password@host/database")
)
```

The runner can use the PostgreSQL store without exposing PostgreSQL details in
source control:

```powershell
$env:ORCHESTRATOR_DATABASE_URL = "postgresql://..."
python runner.py --managed --managed-setup --date 2026-11-20
python runner.py --managed --date 2026-11-20 --only SUB-0001
```
