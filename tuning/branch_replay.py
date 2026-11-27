"""Replay the Pi tool-catalog switch with frozen repository messages and greedy output."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from pi_replay import ROOT, TRACE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=18422)
parser.add_argument("--label", required=True)
parser.add_argument("--resident", action="store_true", help="keep the original prompt resident for the repair control")
parser.add_argument("--alternate", action="store_true", help="switch back to each catalog a second time")
parser.add_argument("--catalog", choices=("both", "tools", "no-tools"), default="both", help="use one catalog throughout as a resident control")
args = parser.parse_args()
trace = json.loads(TRACE.read_text())
results = []
requests = [("read", 101, True), ("recall", 101, False), ("repair", 103, True)]
if args.alternate:
    requests.extend([("recall-again", 103, False), ("repair-again", 105, True)])
for name, message_end, tools_on in requests:
    if (name == "recall" and args.resident) or (args.catalog == "tools" and not tools_on) or (args.catalog == "no-tools" and tools_on):
        continue
    req = dict(trace["payload"], max_tokens=64, temperature=0, seed=1701, stream=False)
    req.pop("stream_options", None)
    req["messages"] = [dict(m) for m in req["messages"][:message_end]]
    req["messages"][0]["content"] = "Repository performance evaluation.\n" + req["messages"][0]["content"]
    if not tools_on:
        req.pop("tools", None)
        req.pop("tool_choice", None)
    start = time.monotonic()
    call = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", data=json.dumps(req).encode(), headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(call, timeout=700) as response:
        result = json.load(response)
    message = result["choices"][0]["message"]
    comparable = [message.get("content"),message.get("reasoning_content"),[c["function"] for c in message.get("tool_calls") or []]]
    row = dict(turn=name, wall_s=round(time.monotonic()-start,4), usage=result["usage"], reply_sha256=hashlib.sha256(json.dumps(comparable,sort_keys=True).encode()).hexdigest())
    results.append(row)
    print(json.dumps(row), flush=True)
    (ROOT/"logs"/"round3"/f"{args.label}-branches.json").write_text(json.dumps(results,indent=2))
