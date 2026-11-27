"""Time every request of one recorded Pi repair with fixed inputs and seeded greedy decoding."""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--port", type=int, required=True)
p.add_argument("--label", required=True)
args = p.parse_args()
directory = root / "logs/round3/fixed-repair-wire"
source = "r3-fixed-repair-4096-a"
index = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
observed = [json.loads(line) for line in (root / "logs" / (source + ".requests.jsonl")).read_text().splitlines()]
if not len(index) == len(observed) or len(index) < 20 or not all(r["status"] == 200 for r in observed):
    raise ValueError("The full Pi trace and completed HTTP request sequence must match")
results = []
catalog = None

@lru_cache(maxsize=512)
def message(key):
    raw = (directory / "messages" / key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != key:
        raise ValueError("Trace message hash mismatch")
    return json.loads(raw)

for i, (entry, actual) in enumerate(zip(index, observed)):
    body = dict(entry["params"])
    messages = list(map(message,entry["messages"]))
    body.update(messages=messages,stream=False,temperature=0,seed=1701+i,
                max_tokens=max(1,actual["output_tokens"]))
    body.pop("max_completion_tokens",None)
    if body.get("tools"):
        catalog = {"tools":body["tools"], "system":messages[0]["content"]}
    elif os.environ.get("INKLING_PI_CATALOG_HISTORY")=="1" and catalog:
        body["chat_template_kwargs"] = {**body.get("chat_template_kwargs",{}),"inkling_previous_pi_catalog":catalog}
    call = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                  data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(call,timeout=300) as response:
        result = json.load(response)
    duration = time.monotonic()-start
    choice = result["choices"][0]
    reply = choice["message"]
    functions = [c["function"] for c in (reply.get("tool_calls") or [])]
    digest = hashlib.sha256(json.dumps([reply.get("content"),reply.get("reasoning_content"),functions,choice["finish_reason"]],sort_keys=True).encode()).hexdigest()
    usage=result["usage"]
    assert usage["prompt_tokens"]>=1500 and usage["completion_tokens"]>0
    results.append(dict(turn=i,wall_s=duration,input=usage["prompt_tokens"],cached=usage.get("prompt_tokens_details",{}).get("cached_tokens",0),
                        output=usage["completion_tokens"],tools=bool(body.get("tools")),sha256=digest))
    print(f"Request {i+1}/{len(index)}, {duration:.3f} s, {usage['completion_tokens']} generated",flush=True)
dest=root/"logs/round3"/(args.label+"-full-replay.json")
dest.write_text(json.dumps(results,indent=2)+"\n")
