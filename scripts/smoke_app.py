"""End-to-end test against a running app through Gradio's API.

uv run python scripts/smoke_app.py http://127.0.0.1:7860 --video x.mp4 [--vtt x.vtt] [--auth user:pass]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from gradio_client import Client, handle_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--video", type=Path)
    ap.add_argument("--vtt", type=Path)
    ap.add_argument("--auth", help="user:pass for a password-protected app")
    args = ap.parse_args()

    auth = tuple(args.auth.split(":", 1)) if args.auth else None
    client = Client(args.url, auth=auth, verbose=False)
    t0 = time.time()
    html, json_file = client.predict(
        handle_file(str(args.video)) if args.video else None,
        "",
        handle_file(str(args.vtt)) if args.vtt else None,
        api_name="/assess",
    )
    secs = time.time() - t0
    data = json.loads(Path(json_file).read_text())
    a = data
    stamps = re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", html)
    checks = {
        "grade is one of the four": a["grade"] in {"Poor", "Average", "Good", "Excellent"},
        "six dimensions scored": len(a["judgement"]["dimensions"]) == 6,
        "report cites timestamps": len(stamps) >= 6,
        "no stack trace in report": "Traceback" not in html,
    }
    print(f"grade={a['grade']} score={a['rubric_score']} holistic={a['holistic_grade']} "
          f"confidence={a['confidence']} in {secs:.0f}s; {len(stamps)} timestamps in report")
    for k, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {k}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
