CREATE TABLE IF NOT EXISTS orchestrator_runs (
    run_id text PRIMARY KEY,
    run_date date NOT NULL,
    trigger text NOT NULL,
    status text NOT NULL,
    config_version text NOT NULL,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL,
    started_at timestamptz,
    completed_at timestamptz,
    due_count integer NOT NULL DEFAULT 0,
    skipped_count integer NOT NULL DEFAULT 0,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS orchestrator_subscriber_runs (
    run_id text NOT NULL REFERENCES orchestrator_runs(run_id) ON DELETE CASCADE,
    subscriber_id text NOT NULL,
    status text NOT NULL,
    attempt integer NOT NULL DEFAULT 0,
    retryable boolean NOT NULL DEFAULT false,
    reason text,
    result jsonb,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL,
    PRIMARY KEY (run_id, subscriber_id)
);

CREATE TABLE IF NOT EXISTS orchestrator_checkpoints (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id text NOT NULL,
    subscriber_id text NOT NULL,
    stage text NOT NULL,
    status text NOT NULL,
    details jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL
);

CREATE TABLE IF NOT EXISTS orchestrator_stop_switches (
    switch text PRIMARY KEY,
    stopped boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL,
    updated_by text
);

CREATE INDEX IF NOT EXISTS orchestrator_runs_status_idx
    ON orchestrator_runs(status, run_date);
CREATE INDEX IF NOT EXISTS orchestrator_subscriber_status_idx
    ON orchestrator_subscriber_runs(run_id, status);
CREATE INDEX IF NOT EXISTS orchestrator_checkpoints_run_idx
    ON orchestrator_checkpoints(run_id, subscriber_id, created_at);

CREATE TABLE IF NOT EXISTS orchestrator_decision_log (
    run_id text NOT NULL,
    subscriber_token text NOT NULL,
    decision jsonb NOT NULL,
    PRIMARY KEY (run_id, subscriber_token)
);
