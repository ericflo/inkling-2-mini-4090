"""Capture one benchmark Pi session's actual request and replay identical tool turns across engines."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "logs/round2/pi-replay.json"


def capture(fixture):
    saved = []

    class Recorder(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, content, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            model = {
                "id": "inkling-2-mini",
                "context_length": 262144,
                "context_window": 262144,
                "max_model_len": 262144,
            }
            self.respond(json.dumps({"data": [model]}).encode(), "application/json")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            saved.append(body)
            chunk = {
                "id": "capture",
                "object": "chat.completion.chunk",
                "model": "inkling-2-mini",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Done."},
                        "finish_reason": "stop",
                    }
                ],
            }
            self.respond(
                ("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode(),
                "text/event-stream",
            )

    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadingHTTPServer(("127.0.0.1", 0), Recorder) as server,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        session = Path(tmp) / "review.jsonl"
        shutil.copyfile(fixture / "review-session.jsonl", session)
        env = dict(
            os.environ,
            PI_CODING_AGENT_DIR=str(Path(tmp) / "pi"),
            PI_OFFLINE="1",
            INKLING_URL=f"http://127.0.0.1:{server.server_port}/v1",
        )
        try:
            subprocess.run(
                [
                    str(ROOT / "pi.sh"),
                    "--offline",
                    "--session",
                    str(session),
                    "--no-context-files",
                    "--no-extensions",
                    "--no-skills",
                    "--no-mcp",
                    "--no-prompt-templates",
                    "--no-approve",
                    "--tools",
                    "read,edit,write,bash",
                    "-p",
                    "Summarize the review in one sentence.",
                ],
                cwd=fixture / "repo",
                env=env,
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=45,
            )
        finally:
            server.shutdown()
            thread.join()
    template = saved[-1]
    messages = template["messages"]
    ends = [
        i + 1
        for i, m in enumerate(messages[:-1])
        if m["role"] == "tool" and messages[i + 1]["role"] == "assistant"
    ]
    if len(ends) < 8:
        raise ValueError("session lacks eight tool turns")
    TRACE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=TRACE.parent, delete=False) as output:
        json.dump(
            {"fixture": fixture.name, "ends": ends[-8:], "payload": template}, output
        )
    Path(output.name).replace(TRACE)
    print(
        f"Captured {len(messages)} messages and eight recorded tool boundaries from {fixture.name}"
    )


def replay(port, label):
    if not TRACE.exists():
        results = ROOT / "logs/pi-results.jsonl"
        entries = (
            (json.loads(line) for line in results.read_text().splitlines())
            if results.exists()
            else ()
        )
        fixture = next(
            (
                ROOT / "logs" / row["fixture"]
                for row in entries
                if row["ingest"] == "recall"
                and row["peak_input"] > 200_000
                and all(row["checks"].values())
                and (ROOT / "logs" / row["fixture"] / "review-session.jsonl").is_file()
            ),
            None,
        )
        if fixture is None:
            raise SystemExit(
                "First run trial.py local-pi 214000 --pi --ingest recall, or use --capture on a saved Pi review."
            )
        capture(fixture)
    trace = json.loads(TRACE.read_text())
    template = trace["payload"]
    results = []
    for end in trace["ends"]:
        req = dict(
            template,
            messages=template["messages"][:end],
            max_tokens=128,
            temperature=float(os.environ.get("INKLING_REPLAY_TEMPERATURE", "0")),
            seed=1701,
            stream=True,
            stream_options={"include_usage": True},
        )
        call = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(req).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.monotonic()
        first = None
        usage = {}
        content, reasoning, calls = [], [], {}
        with urllib.request.urlopen(call, timeout=650) as response:
            for b in response:
                if not b.startswith(b"data: ") or b[6:].strip() == b"[DONE]":
                    continue
                item = json.loads(b[6:])
                if item.get("usage"):
                    usage = item["usage"]
                for choice in item.get("choices", []):
                    delta = choice.get("delta", {})
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
                    for tool in delta.get("tool_calls") or []:
                        function = tool.get("function") or {}
                        fragments = calls.setdefault(
                            str(tool.get("index", 0)), {"name": "", "arguments": ""}
                        )
                        for key in fragments:
                            fragments[key] += function.get(key) or ""
                    if first is None and any(
                        delta.get(x)
                        for x in ("reasoning_content", "content", "tool_calls")
                    ):
                        first = time.monotonic() - start
        if (
            not usage
            or usage["prompt_tokens"] < 200000
            or not usage["completion_tokens"]
        ):
            raise ValueError(
                f"missing deep-context completion for message {end}: {usage}"
            )
        results.append(
            {
                "end": end,
                "reply_sha256": hashlib.sha256(
                    json.dumps(
                        ["".join(content), "".join(reasoning), calls], sort_keys=True
                    ).encode()
                ).hexdigest(),
                "first_output_s": round(first, 4) if first is not None else None,
                "wall_s": round(time.monotonic() - start, 4),
                "input": usage["prompt_tokens"],
                "cached": usage.get("prompt_tokens_details", {}).get(
                    "cached_tokens", 0
                ),
                "output": usage["completion_tokens"],
            }
        )
        print(json.dumps(results[-1]), flush=True)
    (ROOT / "logs/round2" / (label + "-replay.json")).write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", type=Path)
    group.add_argument("--port", type=int)
    p.add_argument("--label", default="pi")
    args = p.parse_args()
    if args.capture:
        capture(args.capture.resolve())
    else:
        replay(args.port, args.label)
