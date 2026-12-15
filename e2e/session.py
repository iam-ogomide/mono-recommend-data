r"""Interactive end-to-end session for CreditCliq.

    python e2e\session.py

Menu: run everything, or one layer at a time (agents, live pipeline, MCP), check services,
or try an agent yourself. Every test run ends with a scoreboard in plain words.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

LAYERS = {
    "1": ("Agents through the orchestrator (all 5 agents, stop switches, bad input)", ["e2e/test_playbooks.py"], False),
    "2": ("Live pipeline on the demo subscribers (real Mongo, vault, audit; fake model)", ["e2e/test_live_run.py"], True),
    "3": ("MCP layer (real OAuth, policy, audit, real subscriber data)", ["e2e/test_mcp_live.py"], False),
    "4": ("EVERYTHING above in one run", ["e2e"], True),
    "9": ("Edge cases: bad subscriber data, gateway guards, runner command line (no model needed)", ["e2e/test_edge_cases.py"], False),
    "8": ("Model gateway: self-check, local model, real agents through it (Gemini only if allowed)", ["e2e/test_gateway.py"], False),
}
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")


def words(test_id: str) -> str:
    name = test_id.split("::")[-1]
    return re.sub(r"^test_", "", name).replace("_", " ")


def scoreboard(output: str) -> None:
    rows = re.findall(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+::\S+)", output, flags=re.M)
    if not rows:
        print("\n(no results found; see the output above)")
        return
    icon = {"PASSED": "PASS", "FAILED": "FAIL", "ERROR": "FAIL", "SKIPPED": "SKIP", "XFAIL": "KNOWN", "XPASS": "PASS"}
    print("\n================ SCOREBOARD ================")
    for status, tid in rows:
        print(f"  {icon[status]:<5} {words(tid)}")
    counts = {k: sum(1 for s, _ in rows if icon[s] == k) for k in ("PASS", "FAIL", "SKIP", "KNOWN")}
    skips = re.findall(r"^SKIPPED \[(\d+)\] \S+: (.+)$", output, flags=re.M)    # pytest groups skipped tests with their reason
    counts["SKIP"] += sum(int(n) for n, _ in skips)
    print(f"\n  {counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
          + (f", {counts['KNOWN']} known issues" if counts["KNOWN"] else ""))
    for n, why in skips:
        print(f"    skipped x{n}: {why[:110]}")


def run_tests(targets, ask_reset):
    env = dict(ENV)
    if ask_reset:
        ans = input("Clear the demo cohort's earlier recommendations first (E2E_RESET)? [y/N] ").strip().lower()
        if ans == "y":
            env["E2E_RESET"] = "1"
    if targets == ["e2e"]:
        env["E2E_SKIP_AGENTS"] = "1"
        print("(the slow real-model agent tests are skipped in this run; option 8 runs them)")
    cmd = [sys.executable, "-m", "pytest", *targets, "-s", "-rA", "--tb=short", "-p", "no:warnings", "-q"]
    print("\n$ " + " ".join(cmd) + "\n")
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, encoding="utf-8", errors="replace")
    print(p.stdout)
    if p.stderr.strip():
        print(p.stderr[-1500:])
    scoreboard(p.stdout)


def services():
    p = subprocess.run([sys.executable, str(HERE / "preflight.py")], cwd=ROOT, env=ENV,
                       capture_output=True, encoding="utf-8", errors="replace")
    print("\n" + p.stdout)


def records():
    p = subprocess.run([sys.executable, str(HERE / "records.py")], cwd=ROOT, env=ENV,
                       capture_output=True, encoding="utf-8", errors="replace")
    print("\n" + p.stdout + (p.stderr[-800:] if p.stderr.strip() else ""))


def playground():
    try:
        from orchestrator.agent_workflow import AgentPlaybook
        from orchestrator.subscriber_adapters import SYNTHETIC_SUBSCRIBER_TOKEN, sample_subscriber_adapters
        from orchestrator.test_agent_workflow import _dispatcher
    except Exception as e:                                    # noqa: BLE001
        print(f"\nCould not load the agents: {type(e).__name__}: {e}")
        return
    agents = [a.value for a in AgentPlaybook]
    dispatcher, _ = _dispatcher()
    adapters = sample_subscriber_adapters()
    print("\nTry an agent on the built-in sample subscriber (score 640 -> 618, a new loan, Standard plan).")
    print("The model is scripted, so nothing leaves your machine.")
    while True:
        for i, a in enumerate(agents, 1):
            print(f"  {i}. {a}")
        pick = input("Agent number (Enter to go back): ").strip()
        if not pick:
            return
        if not pick.isdigit() or not 1 <= int(pick) <= len(agents):
            print("Not a valid number.")
            continue
        agent = agents[int(pick) - 1]
        kw = {}
        if agent == "concierge":
            q = input("What does the subscriber ask? [Why did my score drop?] ").strip()
            kw["question"] = q or "Why did my score drop?"
        if agent == "repayment_coach":
            ev = input("Repayment event [failed]: ").strip()
            kw["repayment_event"] = ev or "failed"
        try:
            result = dispatcher.dispatch_subscriber(agent, SYNTHETIC_SUBSCRIBER_TOKEN, adapters, **kw)
            print("\n" + json.dumps(result, indent=2, default=str, ensure_ascii=False)[:3500] + "\n")
        except Exception as e:                                # noqa: BLE001
            print(f"\n{agent} stopped with {type(e).__name__}: {e}\n")


def main():
    print("CreditCliq end-to-end session")
    services()
    while True:
        print("\nWhat do you want to test?")
        for k, (label, _, _) in LAYERS.items():
            print(f"  {k}. {label}")
        print("  5. Try an agent yourself")
        print("  6. Check services again")
        print("  7. See what the system has recorded (Postgres tables, Mongo collections)")
        print("  q. Quit")
        choice = input("> ").strip().lower()
        if choice == "q":
            return
        if choice in LAYERS:
            _, targets, ask_reset = LAYERS[choice]
            run_tests(targets, ask_reset)
        elif choice == "5":
            playground()
        elif choice == "6":
            services()
        elif choice == "7":
            records()
        else:
            print("Pick 1-6 or q.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nbye")