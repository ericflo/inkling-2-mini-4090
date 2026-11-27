#!/usr/bin/env python3
"""Measure a cold chat through the public API and score retrieval at three depths."""

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--tokens", type=int, default=131072, help="approximate user message length"
)
parser.add_argument("--port", type=int, default=18422)
parser.add_argument("--seed", type=int, default=19)
parser.add_argument("--output", type=int, default=2048)
parser.add_argument("--task", choices=["lookup", "code"], default="lookup")
parser.add_argument("--label", default="default")
parser.add_argument(
    "--after",
    metavar="LABEL",
    help="continue the matching successful lookup from logs/results.jsonl",
)
args = parser.parse_args()
rng = random.Random(args.seed)
tok = Tokenizer.from_file(str(ROOT / "models/official/tokenizer.json"))
names = ["Aster", "Birch", "Cedar"]
answers = [str(rng.randint(1000000, 9999999)) for _ in names]
words = [
    "inspection",
    "bearing",
    "carton",
    "filter",
    "valve",
    "gasket",
    "switch",
    "spring",
    "pump",
    "seal",
    "motor",
    "enclosure",
    "shelf",
    "bench",
    "inlet",
    "duct",
    "spacer",
    "latch",
]
header = f"Archive {rng.getrandbits(64):016x}. Read this inventory and retain the three signed authorizations.\n"
tail = "\nReport the signed authorization numbers for Aster, Birch and Cedar in that order. Give only the three numbers, separated by commas."
if args.task == "code":
    tail = (
        tail.split(" Give only")[0]
        + " Then write a Python function to extract these three authorizations from the text, explaining each step in detail."
    )
# Independently tokenized records end in a newline; the actual server usage is authoritative.
parts = [header]
count = len(tok.encode(header).ids)
goal = args.tokens - len(tok.encode(tail).ids)
for fraction, name, answer in zip(
    [0.03, 0.49, 0.94, 1.0], names + [None], answers + [None]
):
    while count < goal * fraction:
        rec = f"Lot {rng.randrange(1_000_000):06d}: {rng.choice(words)} checked at bay {rng.randrange(100)}; {rng.randrange(90)} pieces cleared.\n"
        parts.append(rec)
        count += len(tok.encode(rec).ids)
    if name:
        note = f"Signed authorization for {name}: {answer}.\n"
        parts.append(note)
        count += len(tok.encode(note).ids)
parts.append(tail)
payload = {
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "".join(parts)}],
    "max_tokens": args.output,
    "temperature": 0,
    "reasoning_effort": "none",
    "stream": False,
}
if args.after:
    prior = [
        r
        for r in map(json.loads, (ROOT / "logs/results.jsonl").open())
        if r["label"] == args.after
        and r["task"] == "lookup"
        and r["seed"] == args.seed
        and r["target"] == args.tokens
        and r["in_order"]
    ]
    if not prior or args.task != "lookup":
        parser.error("--after needs a matching successful lookup and --task lookup")
    payload["messages"].extend(
        [
            {"role": "assistant", "content": prior[-1]["answer"]},
            {
                "role": "user",
                "content": "Repeat the three numbers in order. Then write a Python parser for the signed "
                "authorization lines and show unittest cases for correct order, missing records and duplicate records. "
                "Explain the error handling.",
            },
        ]
    )
req = urllib.request.Request(
    f"http://127.0.0.1:{args.port}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.monotonic()
try:
    with urllib.request.urlopen(req, timeout=3600) as response:
        data = json.load(response)
except urllib.error.HTTPError as exc:
    raise SystemExit(f"HTTP {exc.code}: {exc.read().decode()[:2000]}") from exc
elapsed = time.monotonic() - start
choice = data["choices"][0]
answer_text = choice["message"]["content"] or ""
positions = [answer_text.find(value) for value in answers]
row = {
    "label": args.label,
    "task": "continuation" if args.after else args.task,
    "target": args.tokens,
    "seed": args.seed,
    "seconds": round(elapsed, 3),
    "usage": data["usage"],
    "timings": data.get("timings"),
    "expected": answers,
    "retrieved": [i >= 0 for i in positions],
    "in_order": min(positions) >= 0 and positions == sorted(positions),
    "reasoning_chars": len(choice["message"].get("reasoning_content") or ""),
    "finish": choice["finish_reason"],
    "answer": answer_text,
}
print(json.dumps(row), flush=True)
