#!/usr/bin/env python3
"""Replay growing source-inspection turns at depth and record true first-content latency."""

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

from source_tokens import source_token_file
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent.parent
os.chdir(root)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--port", type=int, required=True)
p.add_argument("--tokens", type=int, required=True)
p.add_argument("--label", required=True)
a = p.parse_args()
tok = Tokenizer.from_file("models/official/tokenizer.json")
ids = [int(v) for v in source_token_file(root).read_text().split(",")]
if not 4096 <= a.tokens <= len(ids) - 4096:
    raise ValueError("fixture does not fit")
url = f"http://127.0.0.1:{a.port}/v1/chat/completions"
messages = [
    {
        "role": "system",
        "content": "You are reviewing a source tree. For each message reply with exactly the review ID at its end.",
    }
]
rows = []
recent_prompts = []
for i, delta in enumerate([a.tokens, 32, 95, 241, 511, 1025, 64, 192, 384, 701]):
    off = 0 if i == 0 else (i * 12341) % a.tokens
    snippet = tok.decode(ids[off : off + delta], skip_special_tokens=False)
    expected = str(419872 + i * 3997)
    messages.append({"role": "user", "content": snippet + "\nReview ID " + expected})
    payload = {
        "model": "inkling-2-mini",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 48,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    content = ""
    first = None
    with urllib.request.urlopen(req, timeout=600) as response:
        for b in response:
            if not b.startswith(b"data: "):
                continue
            data = b[6:].strip()
            if data == b"[DONE]":
                break
            item = json.loads(data)
            for choice in item.get("choices", []):
                part = choice.get("delta", {}).get("content") or ""
                if part and first is None:
                    first = time.monotonic() - start
                content += part
    if first is None or expected not in content:
        raise RuntimeError(f"turn {i} expected {expected}, got {content!r}")
    recent_prompts.append((messages.copy(), content))
    messages.append({"role": "assistant", "content": content})
    rows.append(
        {
            "turn": i,
            "source_tokens": delta,
            "first_content_s": round(first, 4),
            "seconds": round(time.monotonic() - start, 4),
            "answer": content,
        }
    )
    print(json.dumps(rows[-1]), flush=True)
Path(f"logs/round2/{a.label}-turns.json").write_text(json.dumps(rows, indent=2) + "\n")


# A completed sibling turn has overwritten the active suffix. Replaying either older
# prompt now requires the engine to restore an actual saved checkpoint.
for index in (len(rows) - 2, len(rows) - 3):
    history, expected = recent_prompts[index]
    replay = dict(payload, messages=history, stream=False)
    replay.pop("stream_options")
    req = urllib.request.Request(
        url,
        data=json.dumps(replay).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        item = json.load(response)
    actual = item["choices"][0]["message"]["content"]
    cached = item["usage"]["prompt_tokens_details"]["cached_tokens"]
    count = item["usage"]["prompt_tokens"]
    if expected != actual or count - cached > 2:
        raise RuntimeError(
            f"turn {index} checkpoint replay mismatch: {cached}/{count}, {actual!r} vs {expected!r}"
        )
    print(f"Replayed turn {index} exactly, reused {cached}/{count} tokens", flush=True)
