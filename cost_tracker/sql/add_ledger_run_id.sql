-- Existing cost ledgers need this column before starting the updated consumer.
ALTER TABLE cost_ledger ADD COLUMN IF NOT EXISTS run_id text;
CREATE INDEX IF NOT EXISTS idx_ledger_run_id ON cost_ledger (run_id);
