import subprocess
import sys
from pathlib import Path

# Layer test against a fake upstream; superseded by the live MCP step. Not part of the one-command run.
collect_ignore = ["test_mcp_layer.py"]


def pytest_addoption(parser):
    parser.addoption("--stores", default="memory", choices=["memory", "real"],
                     help="memory = in-memory stores; real = Postgres (CCQ_PG_DSN, CCQ_SCHEMA_SQL)")


def pytest_report_header(config):
    """Print which real services are reachable at the top of every run."""
    script = Path(__file__).with_name("preflight.py")
    try:
        p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
        return ["live services:"] + ["  " + l for l in p.stdout.splitlines() if l.strip()]
    except Exception as e:  # noqa: BLE001
        return [f"live services: preflight could not run ({e})"]