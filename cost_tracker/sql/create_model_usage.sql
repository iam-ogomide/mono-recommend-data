-- Unpriced measurements, not entries in the cost ledger.
CREATE TABLE IF NOT EXISTS model_usage (
    event_id text PRIMARY KEY,
    occurred_at timestamptz NOT NULL,
    run_id text NOT NULL,
    subscriber_token text NOT NULL,
    agent text NOT NULL,
    model text NOT NULL,
    route text NOT NULL,
    ok boolean NOT NULL,
    reason text NOT NULL,
    input_tokens integer CHECK (input_tokens >= 0),
    output_tokens integer CHECK (output_tokens >= 0),
    elapsed_seconds numeric CHECK (elapsed_seconds >= 0),
    cpu_seconds numeric CHECK (cpu_seconds >= 0)
);

ALTER TABLE model_usage ADD COLUMN IF NOT EXISTS cpu_seconds numeric CHECK (cpu_seconds >= 0);
CREATE INDEX IF NOT EXISTS idx_model_usage_run ON model_usage (run_id);

CREATE TABLE IF NOT EXISTS model_usage_outbox (
    event_id text PRIMARY KEY,
    receipt jsonb NOT NULL,
    delivered_at timestamptz
);
CREATE INDEX IF NOT EXISTS idx_model_usage_outbox_pending
    ON model_usage_outbox (event_id) WHERE delivered_at IS NULL;
