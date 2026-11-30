"""Terminal client for the local synthetic Concierge chat API."""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv


def _post(url: str, api_key: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        try:
            error = json.load(exc).get("error", "CHAT_REQUEST_FAILED")
        except (ValueError, OSError):
            error = "CHAT_REQUEST_FAILED"
        raise RuntimeError(f"Chat API returned {exc.code}: {error}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError("Cannot reach the local synthetic chat API.") from exc


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", help="Resume a previously created synthetic session ID.")
    args = parser.parse_args()
    key = os.environ.get("CHAT_API_KEY")
    if not key:
        raise RuntimeError("Set CHAT_API_KEY to the key used by the local chat API.")
    base = f"http://127.0.0.1:{int(os.environ.get('CHAT_PORT', '8091'))}"
    session = args.session or _post(f"{base}/v1/sessions", key, {})["session_id"]
    print(f"Synthetic Concierge chat. Session: {session}. Type /quit to exit.")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        if question == "/quit":
            return
        if not question:
            continue
        try:
            result = _post(f"{base}/v1/sessions/{session}/turn", key, {"question": question})
        except RuntimeError as exc:
            print(f"Chat error: {exc}")
            continue
        print(f"concierge> {result['answer']}")
        print(f"  review={result['review_verdict']} needs_human={result['needs_human']} run_id={result['run_id']}")


if __name__ == "__main__":
    main()
