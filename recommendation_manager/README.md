# Recommendation Manager: Phase 1 development

This local-only Manager stores gateway drafts and the complete original shadow
review in PostgreSQL. It lets an operator inspect, edit, approve or discard a
draft. Approval records an **approved, pending-delivery** state: it does not
publish, notify a subscriber, or integrate Eagle Eye. Auto-publishing remains
disabled. Phase 2 needs its own rollout approval and delivery integration;
two Phase 1 cycles do not automatically enable it.

The CLI has no authentication or authorization and is only for a trusted
development machine and database. `--actor` is a self-declared pseudonymous
operator code, not verified identity. The tables and CLI output contain draft
text, credit facts and reviewer comments, so restrict access and protect
terminal output. Application-level encryption, consent, scoped access, a
production admin interface and delivery are not implemented.

## Setup and review

Apply `schema.sql` to the database in `ORCHESTRATOR_DATABASE_URL`. It creates
`recommendation_drafts` and `recommendation_draft_events`; it does not modify
existing recommendation records. The audit schema must already exist in
`AUDIT_DATABASE_URL`. Drafts use the subscriber's vault token, not the
subscriber ID. Model-generated text is scanned for common identifier shapes,
but that check is not a complete privacy guarantee.

Enable `ORCHESTRATOR_SAVE_DRAFTS=1` only for the existing-data gateway test.
The usual dry-run, local-only and explicit unprotected-data-test settings are
still required. Without this flag the existing dry run saves no drafts. A
saved draft is keyed by run, subscriber token and trigger; replaying the same
run does not overwrite the original draft or its admin decision. Each draft
records the run's cycle date, but the system does not automatically determine
whether two real subscriber cycles have elapsed.

From a private PowerShell terminal in the project root:

```powershell
$env:RECOMMENDATION_MANAGER_LOCAL_ADMIN = "1"
.\.venv\Scripts\python.exe -m recommendation_manager list
.\.venv\Scripts\python.exe -m recommendation_manager show <draft-id>
.\.venv\Scripts\python.exe -m recommendation_manager approve <draft-id> --actor admin_dev --revision 0
```

Replace the draft ID and revision with the values from `show`; the revision
prevents approving a draft that changed after it was read. `list --status
approved` and `list --status discarded` show other states. To discard an
unwanted draft, use `discard` with the same arguments as `approve`. Discard
retains the record and decision history; it is **not** a privacy erasure.

To edit, save a JSON object with `title`, `body` and `actions` (an array of
`label`/`screen` objects) in a private local file, then run:

```powershell
.\.venv\Scripts\python.exe -m recommendation_manager edit <draft-id> --actor admin_dev --revision 0 --message-file "<private-json-file>"
```

Edits must pass the recommendation agent's format, fact and content checks.
The original shadow verdict is retained and marked stale after an edit; it is
not represented as a review of the edited wording. Inspect the new revision
before approving.

Each decision first records an approval **request** in the shared audit log;
if audit storage fails, the decision is not applied. The decision itself and
its event are committed together in the Manager database. An audit request
can exist even if the later database transaction fails, so check the Manager
state and event for the actual outcome. Stored `approved` is not proof of
delivery.
