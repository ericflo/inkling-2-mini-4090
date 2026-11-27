"""Compare tokens from host and device speculative verification with the same random stream."""

import argparse
import json
import os
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--port", type=int, required=True)
p.add_argument("--label", required=True)
p.add_argument("--reference")
a = p.parse_args()
base = Path(__file__).resolve().parents[1] / "logs/round2"
rows = []
preamble = ""
if os.environ.get("INKLING_PARITY_PREFIX") == "1":
    source = base.parents[1] / "vendor/ninfer/src/core/paged_kv_cache.cpp"
    preamble = (
        "For background, here is an unrelated source file.\n"
        + source.read_text()[:39000]
        + "\n\n"
    )

for temperature, seed in [(0, 31), (0.72, 23), (0.9, 41)]:
    code = "def group_records(records):\n    result = {}\n    for key, value in records:\n        result.setdefault(key, []).append(value)\n    return result\n"
    req = {
        "model": "inkling-2-mini",
        "messages": [
            {
                "role": "user",
                "content": preamble
                + "Copy this function, then write unit tests for it.\n"
                + code,
            }
        ],
        "max_tokens": 128,
        "temperature": temperature,
        "top_k": 32,
        "top_p": 0.94,
        "seed": seed,
        "reasoning_effort": "none",
    }
    call = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/chat/completions",
        data=json.dumps(req).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(call, timeout=180) as response:
        obj = json.load(response)
    text = obj["choices"][0]["message"]["content"]
    timing = obj["timings"]
    if not text or not timing["draft_n_accepted"]:
        raise RuntimeError("test did not exercise accepted proposals")
    rows.append(
        {
            "temperature": temperature,
            "seed": seed,
            "text": text,
            "offered": timing["draft_n"],
            "accepted": timing["draft_n_accepted"],
        }
    )
out = base / (a.label + "-parity.json")
out.write_text(json.dumps(rows, indent=2) + "\n")
if a.reference:
    baseline = json.loads((base / (a.reference + "-parity.json")).read_text())
    if rows != baseline:
        raise RuntimeError("speculative sampling differs; compare the two parity files")
    print(f"Three 128-token replies and all draft counts matched {a.reference}")
