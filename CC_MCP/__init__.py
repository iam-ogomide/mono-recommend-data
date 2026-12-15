"""
MCP router: CreditChek identity, credit-bureau and Recovapro tools.

Mounted under /mcp by app/main.py. Two ways in:

  * in-process:  ``await execute_tool(name, args)``  (what enrich.py uses; no auth,
                 the caller is trusted code in the same app)
  * HTTP / SSE:  /mcp/call, /mcp/stream, /mcp/batch, /mcp/tools  (signed business
                 token required, per-business tool allow-list, rate limited)

Environment
-----------
CREDITCHEK_TOKEN              CreditChek API token (required for any lookup)
CREDITCHEK_BASE_URL           default https://api.creditchek.africa/v1
CREDITCHEK_VERIFY_TLS         default "true". Set "false" ONLY for a dev proxy.
BUSINESS_TOKEN_SECRET         HS256 secret for HTTP callers (legacy; see the OAUTH section for
                              the MCP_OAUTH_* / MCP_SIGNING_* settings). If unset, every HTTP
                              route except /mcp/info answers 503 (fails closed).
MCP_MAX_BATCH                 max tools per /batch call            (default 10)
MCP_RATE_LIMIT_PER_MIN        calls per client per minute; for a CreditCliq agent, per SUBSCRIBER (default 60)
MCP_RATE_LIMIT_AGENT_PER_MIN  ceiling for one CreditCliq agent across all subscribers   (default 6000)
MCP_RATE_LIMIT_BACKEND_PER_MIN  app backends (run grants, confirmations)                 (default 1200)
MCP_PLAN_QUOTAS_JSON          per-plan paid-call limits: {"entry": {"subscriber_day": 2}, ...}
MCP_TRUSTED_PROXY_HOPS        proxies appending to X-Forwarded-For (default 0); needed behind a load balancer
MCP_ENVIRONMENT               "dev" or "test" switches the live-mode checks off (also off when MCP_OAUTH_DEV_KEYS=true).
                              Anything else is LIVE: see policy.deployment_problems(). Call
                              assert_deployment_ready() at start-up; GET /mcp/ready is the readiness probe
MCP_ALLOW_MEMORY_STATE        "true" accepts per-process state in live (ONE worker only)
MCP_ALLOW_MEMORY_LEDGER       "true" accepts the in-memory pull ledger in live (ONE worker, loses spend on restart)
MCP_STOP_REFRESH_MS           how often a worker re-reads the shared stop switches            (default 1000)
MCP_STOP_MAX_STALE_SECONDS    stop everything but in-process callers when they cannot be read   (default 10)
MCP_STOP_STORE_FAIL_OPEN      "true" disables that fail-closed stop (rollout only)
MCP_RATE_LIMIT_REDIS_TIMEOUT_MS  shared rate limit timeout before the per-worker limit alone applies (default 200)
MCP_OAUTH_RATE_LIMIT_PER_MIN / MCP_OAUTH_FAILURE_LIMIT_PER_MIN   token endpoint limits (see auth.py)
MCP_CACHE_TTL_SECONDS         lookup cache TTL, 0 disables         (default 600)
MCP_CACHE_MAX_ENTRIES         cache size bound                     (default 1000)
MCP_MAX_CONCURRENCY           concurrent upstream calls per loop   (default 8)
MCP_VALIDATE_ARGS             "false" turns off schema checks      (default true)
MCP_STOP_FILE_FAIL_OPEN       "true" lets calls through when MCP_STOP_FILE cannot be read (default false:
                              an unreadable stop file stops every call)
MCP_REQUIRE_AGENT_TOOL_LISTS  "true" skips any CreditCliq agent registered without allowed_tools
                              (default false: it loads with a warning; scopes are its only limit)
MCP_STORE_TIMEOUT_MS          per call to a stored-fact store      (default 3000)
MCP_DRAFT_SCREENS             app screens a drafted action may open (default in agent_tools.py)
MCP_REQUIRE_GRANT_SCOPES      "false" lets a run grant omit the plan and scopes (default true: such a grant is
                              refused, so an agent token can never be wider than the subscriber's plan)
MCP_PLAN_CEILINGS_JSON        optional {"entry": ["credit:facts", ...], ...}: the most each plan may ever get.
                              When set, a grant for an unknown plan is refused, a grant's scopes are clamped
                              to the plan's, and the app backend may send just the plan name

Package layout (split from the original single file mcp.py, plus ports and agent_tools)
-----------------------------------------------------------
auth.py       shared basics, client contract + scopes, OAuth issuer/discovery/checker, run grants
tools.py      tool catalogue, upstream HTTP client (cache, retries, breakers), KYC/credit/Recovapro/income handlers
ports.py      Protocols (ports) and in-memory stores for the stored-fact tools; set_*() registers a real one
agent_tools.py  subject-from-token tools for CreditCliq agents (no BVN argument): cycle context, the scheduled
              paid score pull (identity vault -> bureau -> snapshot), snapshot diff, answer packs, guidance
              search, repayment reads, recommendation history and drafts
stores_mongo.py  OPTIONAL MongoDB-backed ports for CreditCliq's stores (subscribers, repayments, snapshots, vault);
              not imported here: the app calls stores_mongo.install_from_env() at startup (needs pymongo>=4.13)
redaction.py  allowlists, PII scan, output schemas, tool versions
policy.py     authorize(), stop switches, audit, consent, quotas/pull ledger/idempotency, confirmations
server.py     execute_tool, REST routes, /mcp JSON-RPC, protocol 2026-07-28

Import order is auth -> tools -> ports -> agent_tools -> redaction -> policy -> server. A few functions import
from a later file at call time ("back-edge" comments) to avoid circular imports.
"""

from .auth import *          # noqa: F401,F403
from .tools import *         # noqa: F401,F403
from .ports import *         # noqa: F401,F403
from .agent_tools import *   # noqa: F401,F403
from .redaction import *     # noqa: F401,F403
from .policy import *        # noqa: F401,F403
from .server import *        # noqa: F401,F403

# Names the app imports by name (see the OAuth section: app/main.py mounts these).
from .auth import router, well_known_router          # noqa: F401
from .server import execute_tool                     # noqa: F401