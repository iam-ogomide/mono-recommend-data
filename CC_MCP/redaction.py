"""Output redaction, allowlists, PII scan, output schemas and tool versions.

Part of the CreditChek MCP server package (split from the original single-file mcp.py).
See __init__.py for the environment variables.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

from .tools import (
    TOOLS,
    _num,
)
from .auth import (
    ClientContext,
    ClientType,
    RedactionProfile,
)
from .agent_tools import (          # registers the agent tools in TOOLS before the loop below
    TOOL_ALIASES,
    AGENT_ALLOW,
    AGENT_OUTPUT_SUCCESS,
    AGENT_SCAN_EXEMPT_KEYS,
)

# ── REDACTION (enforced here; the profile comes from the verified client type) ─
#
# Four layers, as in the architecture:
#   1. field allowlist  - only paths named for this tool pass; unknown fields drop
#   2. pattern scan     - BVN/NIN, NUBAN, phone and email patterns in what is left
#                         BLOCK the whole result
#   3. error sanitising - upstream error text is replaced by a generic message
#   4. no rule = no data - a tool without an allowlist is blocked for agents
# Logs carry counts and field PATHS, never values.
#
# MCP_REDACTION_MODE=report computes and logs everything but returns the original
# result, so a rollout can be checked against real traffic first. Default: enforce.
# Clients cannot influence the mode or the profile.


class RedactionBlocked(Exception):
    def __init__(self, code: str, message: str, hits: Optional[list[str]] = None):
        super().__init__(message)
        self.code = code
        self.hits = hits or []


def _redaction_mode() -> str:
    mode = os.getenv("MCP_REDACTION_MODE", "enforce").strip().lower()
    return "report" if mode == "report" else "enforce"


_PII_PATTERNS = {
    "bvn_nin": re.compile(r"(?<!\d)\d{11}(?!\d)"),
    "nuban": re.compile(r"(?<!\d)\d{10}(?!\d)"),
    "phone": re.compile(r"(?<!\d)(?:\+?234|0)[789][01]\d{8}(?!\d)"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}
# Keys whose string values may be long digit runs that are NOT identifiers:
#   mandate_id    the caller's own input, echoed back
#   amounts       bureaus sometimes send an unformatted amount as a string
#                 ("20094300000"); these keys can only hold an aggregate amount
#   draft_id, id  our own ids (a random hex id can hold 10 or 11 digits in a row)
_AMOUNT_KEYS = frozenset({"totalborrowed", "totaloutstanding", "totaloverdue",
                          "totalmonthlyinstallment", "highestloanamount"})
_SCAN_EXEMPT_KEYS = frozenset({"mandate_id"}) | _AMOUNT_KEYS | AGENT_SCAN_EXEMPT_KEYS


def scan_for_pii(obj: Any, _key: str = "") -> list[str]:
    """Names of the patterns found in any string value. Numbers are not scanned
    (a 10-digit amount is not a NUBAN)."""
    hits: set[str] = set()
    if isinstance(obj, str):
        if _key not in _SCAN_EXEMPT_KEYS:
            hits.update(name for name, rx in _PII_PATTERNS.items() if rx.search(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            hits.update(scan_for_pii(v, str(k).lower()))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            hits.update(scan_for_pii(v, _key))
    return sorted(hits)


def _project(obj: Any, allowed: frozenset[str], path: str, dropped: set[str]) -> Any:
    """Keep only scalar leaves whose dotted, lower-cased path (list positions
    ignored) is in `allowed`. Containers with nothing kept disappear."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            p = f"{path}.{str(k).lower()}" if path else str(k).lower()
            if isinstance(v, (dict, list)):
                sub = _project(v, allowed, p, dropped)
                if sub:
                    out[k] = sub
            elif p in allowed:
                out[k] = v
            else:
                dropped.add(p)
        return out
    if isinstance(obj, list):
        items: list[Any] = []
        for v in obj:
            if isinstance(v, (dict, list)):
                sub = _project(v, allowed, path, dropped)
                if sub:
                    items.append(sub)
            elif path in allowed:
                items.append(v)
            else:
                dropped.add(path)
        return items
    return obj


# Allowlists for AUTOMATED_AGENT (hosted agents, CI, CreditCliq agents). STAFF
# uses the same lists until reason-gated masked access exists. The bureau list
# comes from real FirstCentral and CRC individual responses; SME, Registry and the
# per-loan blocks (loanHistory, loanPerformance, creditEnquiries) have no sample
# yet and are dropped. To extend any list: run MCP_REDACTION_MODE=report against a
# real response, read the dropped paths in the log, add fact fields only (never
# name, phone, address, ids or free text).
_IDENTITY_FACTS = frozenset({
    "status", "data.verification.status", "verification.status",   # "VERIFIED"; the
    # second form is the unwrapped (normalize=True) shape. reference ids stay out.
    "identity_match.first_name", "identity_match.last_name",
    "identity_match.dob", "identity_match.checked", "identity_match.matched",
})
# data.score of a bureau response is an object of aggregates (FirstCentral and CRC
# share most of these). Report/enquiry reference numbers and ids are left out.
_BUREAU_SCORE_FIELDS = (
    "totalNoOfDelinquentFacilities", "totalNoOfLoans", "totalNoOfActiveLoans",
    "totalNoOfClosedLoans", "totalNoOfPerformingLoans", "totalNoOfOverdueAccounts",
    "totalNoOfInstitutions", "maxNoOfDays", "totalBorrowed", "totalOutstanding",
    "totalOverdue", "totalMonthlyInstallment", "highestLoanAmount", "lastReportedDate",
)
_BUREAU_FACTS = frozenset(
    {"score", "creditscore", "searcheddate"}
    | {f"score.{f.lower()}" for f in _BUREAU_SCORE_FIELDS}
    # the same, if a response arrives still wrapped in "data"
    | {"data.score", "data.creditscore", "data.searcheddate"}
    | {f"data.score.{f.lower()}" for f in _BUREAU_SCORE_FIELDS}
)
_MANDATE_STATUS = frozenset({"success", "mandate_id", "status", "is_active", "next_debit_date"})
_MANDATE_FACTS = _MANDATE_STATUS | {
    "outstanding_balance", "collected_amount", "total_amount_due", "frequency",
}
_FANOUT_FACTS = frozenset(
    {"bureaus_queried", "bureaus_failed", "aggregated", "results.bureau",
     "failed.bureau", "failed.code", "failed.retryable"}   # failed.error is free text
    | {f"results.data.{p}" for p in _BUREAU_FACTS}
)
# Withheld from agents (INTERNAL callers still get them): annual_edti,
# average_monthly_edti and recommended_loan_amount read as credit decisions, and no
# agent acts alone on money; tithe_offering can reveal religion; gambling is a
# sensitive behaviour. Add them here only when product decides an agent may see them.
_INCOME_FACTS = frozenset({
    "success", "average_monthly_income", "total_received", "total_spent",
    "estimated_monthly_recurring_expenses", "average_monthly_balance",
    "number_of_active_months", "monthly_balances.period", "monthly_balances.amount",
    *(f"spending_by_category.{c}" for c in (
        "atm", "airtime", "transfers", "party", "rent", "tv", "investment", "loans",
        "education", "transport", "electricity", "tax")),
})

_ALLOW: dict[str, frozenset[str]] = {
    **{t: _IDENTITY_FACTS for t in (
        "kyc_verify_bvn", "kyc_verify_nin", "kyc_verify_drivers_license",
        "kyc_verify_international_passport", "kyc_verify_account_number",
        "kyc_verify_cac_rc", "kyc_intelligent_verify")},
    **{t: _BUREAU_FACTS for t in (
        "credit_crc_individual", "credit_registry_individual",
        "credit_firstcentral_individual", "credit_crc_sme",
        "credit_firstcentral_sme", "credit_sme_premium")},
    "credit_intelligent_bureau_check": _FANOUT_FACTS,
    "recovapro_check_mandate_status": _MANDATE_STATUS,
    "recovapro_verify_mandate": _MANDATE_FACTS,         # no borrower block, no raw_response
    "recovapro_get_mandate_details": _MANDATE_FACTS,
    "income_get_insight": _INCOME_FACTS,
    **{alias: _INCOME_FACTS for alias, target in TOOL_ALIASES.items() if target == "income_get_insight"},
    **AGENT_ALLOW,
}


# ── OUTPUT SCHEMAS AND TOOL VERSIONS ─────────────────────────────────────────
#
# Every tool advertises an outputSchema describing its structuredContent, and a
# version in _meta. A result is EITHER the tool's success shape OR the error
# envelope (isError true), so the schema is anyOf[success, error]: a client that
# validates structuredContent without looking at isError must not reject errors.
#
# The success schemas name the fields the redaction allowlists let through. Only
# what THIS file builds is typed: income_get_insight (numbers or null) and the
# bureau fan-out wrapper. Identity, bureau and mandate results are shaped by the
# upstream APIs, so those schemas name properties and leave them untyped and open.
# This is not caution for its own sake: the upstream envelope's status is the boolean
# true, and a schema that said "string" made the official MCP SDK reject every
# successful identity call. Tighten a field only from a real recorded response, and
# only with test_real_client.py (or the SDK) as the check. Spellings are kept to the
# plain subset that every client handles: no type arrays, closed-world flags only
# where the shape is known.
#
# Versioning: a change that could break a caller's parsing ships as a NEW tool
# name (for example income_get_insight_v2, added to TOOL_SCOPE), and the old one
# is marked in TOOL_DEPRECATIONS with a sunset date partners are told about.
# Additive changes bump the minor version in TOOL_VERSIONS.

_NUM_OR_NULL = {"anyOf": [{"type": "number"}, {"type": "null"}]}

_ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Returned with isError true.",
    "properties": {
        "error": {"type": "string", "description": "Human-readable reason, never a personal value"},
        "code": {"description": "Stable machine code such as not_found or rate_limited"},
        "retryable": {"description": "True when trying again may succeed"},
        "request_id": {"description": "Quote this when asking for support"},
    },
    "required": ["error"],
    "additionalProperties": True,
}

_VERIFICATION: dict[str, Any] = {"description": "Verification block from the upstream"}
_BUREAU_PROPS: dict[str, Any] = {
    "score": {"description": "Aggregate counts and amounts only; no account-level detail. Fields: "
                             + ", ".join(sorted(_BUREAU_SCORE_FIELDS))},
    "creditScore": {}, "searchedDate": {},
}
_OUTPUT_SUCCESS: dict[str, dict[str, Any]] = {
    "identity": {"type": "object", "properties": {
        "status": {"description": "The upstream envelope status (true when the record was found)"},
        "verification": _VERIFICATION,
        "data": {"description": "Upstream record, redacted to the allowed facts"},
        "identity_match": {"description": "Present when names or date of birth were supplied; "
                                          "fields first_name, last_name, dob, checked, matched"},
    }, "additionalProperties": True},
    "bureau": {"type": "object", "properties": {
        **_BUREAU_PROPS, "data": {"description": "Upstream payload; same fields as the top level"},
    }, "additionalProperties": True},
    "bureau_fanout": {"type": "object", "properties": {
        "bureaus_queried": {}, "bureaus_failed": {}, "aggregated": {},
        "results": {"type": "array", "items": {"type": "object", "properties": {
            "bureau": {"type": "string"}, "data": {}}, "additionalProperties": True}},
        "failed": {"type": "array", "items": {"type": "object", "properties": {
            "bureau": {"type": "string"}, "code": {}, "retryable": {}}, "additionalProperties": True}},
    }, "additionalProperties": True},
    "mandate": {"type": "object", "properties": {
        k: {} for k in ("success", "mandate_id", "status", "is_active", "next_debit_date",
                        "outstanding_balance", "collected_amount", "total_amount_due", "frequency")
    }, "additionalProperties": True},
    "income": {"type": "object", "properties": {
        "success": {"type": "boolean"},
        **{k: _NUM_OR_NULL for k in (
            "average_monthly_income", "total_received", "total_spent",
            "estimated_monthly_recurring_expenses", "average_monthly_balance", "number_of_active_months")},
        "monthly_balances": {"type": "array", "items": {"type": "object", "properties": {
            "period": {}, "amount": _NUM_OR_NULL}, "additionalProperties": True}},
        "spending_by_category": {"type": "object", "properties": {
            c: _NUM_OR_NULL for c in ("atm", "airtime", "transfers", "party", "rent", "tv", "investment",
                                      "loans", "education", "transport", "electricity", "tax")},
            "additionalProperties": True},
    }, "additionalProperties": True},
}


_OUTPUT_SUCCESS.update(AGENT_OUTPUT_SUCCESS)      # keyed by the dotted tool name


def _output_kind(tool_name: str) -> str:
    tool_name = TOOL_ALIASES.get(tool_name, tool_name)
    if tool_name in AGENT_OUTPUT_SUCCESS:
        return tool_name
    if tool_name.startswith("kyc_"):
        return "identity"
    if tool_name == "credit_intelligent_bureau_check":
        return "bureau_fanout"
    if tool_name.startswith("credit_"):
        return "bureau"
    if tool_name.startswith("recovapro_"):
        return "mandate"
    return "income"


def output_schema_for(tool_name: str) -> dict[str, Any]:
    return {"anyOf": [_OUTPUT_SUCCESS[_output_kind(tool_name)], _ERROR_SCHEMA]}


TOOL_VERSIONS: dict[str, str] = {}          # tool name -> "major.minor"; absent means "1.0"
TOOL_DEPRECATIONS: dict[str, dict[str, str]] = {}   # tool name -> {"replacedBy": ..., "sunset": "YYYY-MM-DD"}

def _tool_meta(tool_name: str) -> dict[str, Any]:
    meta: dict[str, Any] = {"creditchek.com/toolVersion": TOOL_VERSIONS.get(tool_name, "1.0")}
    if tool_name in TOOL_DEPRECATIONS:
        meta["creditchek.com/deprecated"] = TOOL_DEPRECATIONS[tool_name]
    return meta


for _t in TOOLS:
    _t["outputSchema"] = output_schema_for(_t["name"])
    _t["_meta"] = _tool_meta(_t["name"])


_NUMERIC_STRING = re.compile(r"^-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")


def _coerce_numeric_strings(obj: Any) -> Any:
    """Bureaus return the same kind of figure as 7, "7" or "6,629,385". Agents get
    numbers. Runs AFTER the pattern scan, so an id-like digit string is caught first."""
    if isinstance(obj, str):
        if _NUMERIC_STRING.match(obj):
            n = _num(obj)
            if n is not None:
                return int(n) if n == int(n) else n
        return obj
    if isinstance(obj, dict):
        return {k: _coerce_numeric_strings(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_numeric_strings(v) for v in obj]
    return obj


def redact_result(
    tool_name: str, result: Any, profile: RedactionProfile
) -> tuple[Any, dict[str, Any]]:
    """-> (redacted result, report). Raises RedactionBlocked."""
    if profile is RedactionProfile.INTERNAL:
        return result, {"removed": 0, "paths": []}
    allowed = _ALLOW.get(tool_name)
    if allowed is None:
        raise RedactionBlocked("no_redaction_rule", f"{tool_name} has no redaction rule for this client")
    dropped: set[str] = set()
    projected = _project(result, allowed, "", dropped)
    hits = scan_for_pii(projected)
    if hits:
        raise RedactionBlocked("pii_blocked", "Result blocked: it matched a personal-data pattern", hits)
    if tool_name.startswith("credit_"):
        projected = _coerce_numeric_strings(projected)
    return projected, {"removed": len(dropped), "paths": sorted(dropped)}


def _apply_redaction(
    tool_name: str, result: Any, client: ClientContext, audit: Optional[dict[str, Any]] = None
) -> Any:
    profile = client.redaction_profile
    mode = _redaction_mode()
    try:
        redacted, report = redact_result(tool_name, result, profile)
    except RedactionBlocked as e:
        logger.warning("Redaction %s: tool=%s profile=%s rule=%s patterns=%s",
                       "WOULD BLOCK" if mode == "report" else "BLOCKED",
                       tool_name, profile.value, e.code, e.hits)
        if audit is not None:
            audit["redaction"] = {"blocked": e.code, "pattern_hits": e.hits, "mode": mode}
        if mode == "report":
            return result
        raise
    if audit is not None:
        audit["redaction"] = {"removed": report["removed"], "paths": report["paths"][:30],
                              "mode": mode}
    if report["removed"]:
        logger.info("Redaction: tool=%s profile=%s fields_removed=%d", tool_name,
                    profile.value, report["removed"])
        if mode == "report":  # key paths only, never values; used to tune allowlists
            logger.info("Redaction report paths for %s: %s", tool_name, report["paths"])
    return result if mode == "report" else redacted


_OWN_MESSAGE_CODES = frozenset({
    "invalid_input", "unknown_tool", "consent_required", "not_permitted",
    "not_configured", "no_subscriber", "no_identity", "invalid_state", "terms_changed", "no_redaction_rule", "pii_blocked", "sandbox_only",
})
_GENERIC_ERRORS = {
    "rejected": "The provider rejected the request",
    "not_found": "Record not found or not accessible",
    "auth": "Upstream authentication failed",
    "forbidden": "Not permitted by the provider plan",
    "rate_limited": "Upstream rate limit reached, try again later",
    "upstream_error": "Upstream service error",
    "unrecognised_payload": "The provider's response could not be read",
    "internal": "Internal error",
}


def _public_error(message: str, code: Optional[str], client: ClientContext) -> str:
    """Upstream error text can echo names, BVNs or provider free text. Everyone
    except INTERNAL callers gets our own wording, chosen by error code."""
    if client.client_type is ClientType.INTERNAL or _redaction_mode() == "report":
        return message
    if code in _OWN_MESSAGE_CODES and not scan_for_pii(message):
        return message
    return _GENERIC_ERRORS.get(code or "", "The request could not be completed")