r"""Model gateway, end to end. Drives your gateway's own modes and judges them from its usage records.

    pytest e2e\test_gateway.py -s

Needs nothing for the self-checks. The local-model tests need your local server running
(default http://127.0.0.1:8080, key LLAMA_API_KEY). Anything that would call Gemini is OFF unless you set
    $env:E2E_ALLOW_EXTERNAL = "1"
and then it sends only the gateway's fixed probe prompt or its built-in sample agent data, never subscriber data.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

LOCAL_URL = os.environ.get("E2E_LLM_URL", "http://127.0.0.1:8080")
DEAD_URL = "http://127.0.0.1:9"                      # nothing listens here: simulates the local model being down
LONG_DIGITS = re.compile(r"\b\d{10,}\b")               # a whole number of 10+ digits, not digits inside a hex id
AGENT_LIMIT = os.environ.get("E2E_AGENT_LIMIT", "1")   # questions per agent; each can take minutes on a CPU


def reachable(url: str) -> bool:
    try:
        urllib.request.urlopen(url.rstrip("/") + "/health", timeout=3)
        return True
    except urllib.error.HTTPError as e:
        return e.code != 503                          # 503 = llama-server is still loading the model; anything else = it answered
    except (urllib.error.URLError, OSError):
        return False


def need_local():
    if not reachable(LOCAL_URL):
        pytest.skip(f"local model server not reachable at {LOCAL_URL}; start it, or set E2E_LLM_URL")


def need_external():
    if os.environ.get("E2E_ALLOW_EXTERNAL") != "1":
        pytest.skip("Gemini tests are off: set $env:E2E_ALLOW_EXTERNAL = '1' to allow the fixed probe prompt")
    if not (os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL")):
        pytest.skip("GEMINI_API_KEY and GEMINI_MODEL must be set")


def gateway(args, usage_file: Path, timeout=900):
    cmd = [sys.executable, "-m", "model_gateway.gateway", *args, "--usage-file", str(usage_file)]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)


def records(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def routes(recs):
    return [(r.get("route"), r.get("ok"), str(r.get("reason"))) for r in recs]


# ---- no dependencies ---------------------------------------------------------------
def test_the_gateways_own_self_check_passes(tmp_path):
    p = gateway(["--selftest"], tmp_path / "u.jsonl", timeout=120)
    assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]


def test_a_failed_attempt_escalates_and_an_identifier_is_blocked(tmp_path):
    p = gateway(["--demo"], tmp_path / "u.jsonl", timeout=120)
    assert p.returncode == 0, (p.stdout + p.stderr)[-1500:]


def test_with_no_model_available_the_gateway_says_so_and_records_it(tmp_path):
    f = tmp_path / "u.jsonl"
    p = gateway(["--probe", "--local-url", DEAD_URL], f, timeout=180)       # local down, no external tier configured
    recs = records(f)
    print("\n  records:", routes(recs))
    assert any(r.get("route") == "unavailable" for r in recs), (p.stdout + p.stderr)[-1000:]
    assert p.returncode != 0 or "navailable" in (p.stdout + p.stderr)


# ---- local model ---------------------------------------------------------------------
def test_a_real_call_is_answered_by_the_local_model_and_recorded(tmp_path):
    need_local()
    f = tmp_path / "u.jsonl"
    p = gateway(["--probe", "--local-url", LOCAL_URL], f)
    recs = records(f)
    print("\n  records:", routes(recs))
    assert p.returncode == 0, (p.stdout + p.stderr)[-1200:]
    assert any(r.get("route") == "local" and r.get("ok") for r in recs), "no successful local call recorded"


@pytest.mark.parametrize("agent", ["income", "concierge", "recommender", "guardian"])
def test_each_real_agent_works_through_the_gateway_on_the_local_model(tmp_path, agent):
    need_local()
    if os.environ.get("E2E_SKIP_AGENTS") == "1":
        pytest.skip("E2E_SKIP_AGENTS=1: quick run, the slow real-agent tests are skipped")
    f = tmp_path / "u.jsonl"
    p = gateway(["--run", agent, "--limit", AGENT_LIMIT, "--local-url", LOCAL_URL], f)
    recs = records(f)
    print(f"\n  {agent}: {routes(recs)}  ({len(recs)} model call(s) for {AGENT_LIMIT} question(s))")
    assert p.returncode == 0, (p.stdout + p.stderr)[-1200:]
    assert recs, "the gateway recorded no calls"
    assert {r.get("route") for r in recs} <= {"local", "external", "unavailable"}
    assert not LONG_DIGITS.search(f.read_text(encoding="utf-8", errors="replace")), "a long number is in the usage records"


# ---- Gemini (opt-in) -----------------------------------------------------------------
def test_with_the_local_model_down_the_gateway_falls_back_to_gemini(tmp_path):
    need_external()
    f = tmp_path / "u.jsonl"
    p = gateway(["--probe", "--local-url", DEAD_URL, "--external-model", os.environ["GEMINI_MODEL"]], f)
    recs = records(f)
    print("\n  records:", routes(recs))
    assert p.returncode == 0, (p.stdout + p.stderr)[-1200:]
    local_fail = [r for r in recs if r.get("route") == "local" and not r.get("ok")]
    assert local_fail and str(local_fail[0].get("reason")).startswith("local_error"), "the failed local attempt was not recorded"
    assert any(r.get("route") == "external" and r.get("ok") for r in recs), "Gemini did not answer"


@pytest.mark.parametrize("agent", ["income", "concierge", "recommender", "guardian"])
def test_each_real_agent_works_through_the_gateway_on_gemini_alone(tmp_path, agent):
    """Local model skipped (dead address). Sends only the gateway's built-in sample agent data to Gemini."""
    need_external()
    f = tmp_path / "u.jsonl"
    p = gateway(["--run", agent, "--limit", AGENT_LIMIT, "--local-url", DEAD_URL,
                 "--external-model", os.environ["GEMINI_MODEL"]], f)
    recs = records(f)
    ext = [r for r in recs if r.get("route") == "external"]
    print(f"\n  {agent} on {os.environ['GEMINI_MODEL']}: {routes(recs)}")
    assert p.returncode == 0, (p.stdout + p.stderr)[-1200:]
    assert ext, "Gemini was never called"
    assert all(r.get("ok") for r in ext), "a Gemini call failed"
    assert not LONG_DIGITS.search(f.read_text(encoding="utf-8", errors="replace"))