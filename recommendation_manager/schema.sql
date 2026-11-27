-- Apply to the orchestrator database after reviewing access and encryption.
CREATE TABLE IF NOT EXISTS recommendation_drafts (
    draft_id text PRIMARY KEY,
    run_id text NOT NULL,
    cycle_date date NOT NULL,
    subscriber_token text NOT NULL CHECK (subscriber_token ~ '^subtok_[0-9a-f]{24}$'),
    trigger_code text NOT NULL,
    reviewed jsonb NOT NULL,
    message jsonb NOT NULL,
    review_stale boolean NOT NULL DEFAULT false,
    status text NOT NULL CHECK (status IN ('draft', 'approved', 'discarded')),
    revision integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL,
    UNIQUE (run_id, subscriber_token, trigger_code)
);

CREATE INDEX IF NOT EXISTS recommendation_drafts_status_idx
    ON recommendation_drafts (status, created_at);

CREATE TABLE IF NOT EXISTS recommendation_draft_events (
    event_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    draft_id text NOT NULL REFERENCES recommendation_drafts(draft_id),
    action text NOT NULL CHECK (action IN ('created', 'edited', 'approved', 'discarded')),
    actor text NOT NULL,
    revision integer NOT NULL,
    occurred_at timestamptz NOT NULL
);
