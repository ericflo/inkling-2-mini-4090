#!/usr/bin/env python3
"""Test a read-only Pi session switching to tool-free recall near its 262k limit."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs"
STUDY = LOG / "round3/catalog-recall"
WIRE = "From the reviewed source, answer this cross-subsystem"
HTTP = "src/serve/http_server.cpp"
FACTS = {
    "tool_name_limit": (128, "src/serve/anthropic_schema.cpp"),
    "suffix_count": (7, "src/targets/inkling2/impl/frontend/tokenizer.cpp"),
    "last_suffix": ("d", "src/targets/inkling2/impl/frontend/tokenizer.cpp"),
    "transfer_event_flag": ("cudaEventDisableTiming", "src/core/pinned_transfer.cu"),
    "event_capacity": (512, HTTP),
}
TASK = """Use only the source already in this conversation. Return one JSON object with the fields below.
In the Anthropic translator, what is the byte limit enforced for a tool name (tool_name_limit)?
In the tokenizer's list of apostrophe suffixes, how many are there (suffix_count) and which string is last (last_suffix)?
What exact CUDA flag does the pinned transfer pool use when creating its completion event (transfer_event_flag)?
In the supplemental HTTP server snapshot, what is the event replay capacity (event_capacity) and the exact spelling of its locally renamed C++ constant (event_constant)?
Include citations as a JSON array of repository-relative source paths. Use numbers for the three counts. Use strings for identifiers."""

def prepare():
    record = next(row for row in map(json.loads, (LOG / "pi-results.jsonl").open()) if row["label"] == "r3-fixed-repair-4096-a")
    fixture = LOG / record["fixture"]
    repo = fixture / "repo"
    history = (fixture / "review-session.jsonl").read_text().splitlines()
    # The fixed-path benchmark archives its checkout after completion. Pi checks
    # the session header against the current physical directory before resuming.
    header=json.loads(history[0])
    if header.get("type")!="session":
        raise ValueError("expected a Pi session header")
    header["cwd"]=str(repo)
    history[0]=json.dumps(header,separators=(",",":"))
    stop = next(i for i, line in enumerate(history) if WIRE in line)
    if json.loads(history[stop - 1]).get("message", {}).get("role") == "system":
        stop -= 1
    STUDY.mkdir(exist_ok=True)
    snap = STUDY / "supplemental-source.txt"
    # Keep both the path and the nonce identical across fresh servers. The nonce appears
    # only in this private local fixture and never in the question or earlier replies.
    if not snap.exists():
        renamed = "kLocalReplayCapacity" + secrets.token_hex(3).upper()
        tok = Tokenizer.from_file(str(ROOT / "models/official/tokenizer.json"))
        chunks = []
        used = 0
        for path in sorted((repo / "src/ops").rglob("*")):
            relative = path.relative_to(repo).as_posix()
            if path.suffix not in {".cu", ".cuh", ".cpp", ".h"} or relative in record["read_files"]:
                continue
            section = "\n--- " + relative + " ---\n" + path.read_text()
            size = len(tok.encode(section).ids)
            if size + used > 30000:
                continue
            chunks.append(section)
            used += size
            if used > 29950:
                break
        http = (repo / HTTP).read_text()
        assert "kEventReplayCapacity = 512;" in http
        sample = "\n--- " + HTTP + " (locally renamed snapshot) ---\n" + http.replace("kEventReplayCapacity", renamed)
        # Keep the declaration and as much following implementation as fits.
        sample = tok.decode(tok.encode(sample).ids[:33700-used], skip_special_tokens=False)
        payload = "".join(chunks) + sample
        assert (renamed+" = 512;") in payload
        tmp = snap.with_suffix(".tmp")
        tmp.write_text(payload)
        tmp.replace(snap)
    nonce = re.search(r"(kLocalReplayCapacity[0-9A-F]{6}) = 512;", snap.read_text()).group(1)
    return repo, "\n".join(history[:stop])+"\n", snap, nonce

def run(label):
    repo, history, snap, nonce = prepare()
    dest = LOG / label
    dest.mkdir(exist_ok=True)
    session = dest / "session.jsonl"
    session.write_text(history)
    session.with_suffix(".jsonl.inkling-catalog.json").unlink(missing_ok=True)
    state = dest / "pi-state"
    state.mkdir(exist_ok=True)
    (state / "settings.json").write_text(json.dumps({"compaction":{"enabled":True,"reserveTokens":2048}}))
    env = dict(os.environ, PI_OFFLINE="1", PI_CODING_AGENT_DIR=str(state))
    cmd = [str(ROOT/"pi.sh"),"--offline","--session",str(session),"--no-context-files","--no-extensions",
           "--no-skills","--no-mcp","--no-prompt-templates","--no-approve","--mode","json","-p"]
    phases = {}
    for phase, arguments in [
        ("prime", ["--tools","read,grep,find,ls","@"+str(snap),"Keep this supplemental source snapshot for the next review. Reply only with Read complete."]),
        ("recall", ["--no-tools",TASK]),
    ]:
        started = time.monotonic()
        with (dest/(phase+".jsonl")).open("w") as out, (dest/(phase+".log")).open("w") as err:
            code = subprocess.run(cmd+arguments, cwd=repo, env=env, stdout=out, stderr=err, timeout=360).returncode
        events = list(map(json.loads,(dest/(phase+".jsonl")).read_text().splitlines()))
        messages = [e["message"] for e in events if e.get("type")=="message_end" and e.get("message",{}).get("role")=="assistant"]
        last = messages[-1] if messages else {}
        phases[phase] = {"status":code,"seconds":round(time.monotonic()-started,3),"usage":last.get("usage",{}),
            "tools":sum(e.get("type")=="tool_execution_start" for e in events),
            "compactions":sum(e.get("type")=="auto_compaction_start" for e in events),
            "answer":"".join(x.get("text","") for x in last.get("content",[]) if x.get("type")=="text")}
    answer = {}
    for start in re.finditer(r"\{",phases["recall"]["answer"]):
        try:
            candidate,_ = json.JSONDecoder().raw_decode(phases["recall"]["answer"][start.start():])
        except ValueError:
            continue
        if isinstance(candidate,dict) and "tool_name_limit" in candidate:
            answer=candidate
            break
    facts = dict(FACTS,event_constant=(nonce,HTTP))
    checks={key:type(answer.get(key)) is type(value) and answer[key]==value for key,(value,_) in facts.items()}
    citations=answer.get("citations",[])
    paths={re.sub(r":\d+(?:-\d+)?$","",c.strip("`")) for c in citations if isinstance(c,str)} if isinstance(citations,list) else set()
    references={path:path in paths for _,path in facts.values()}
    usage=phases["recall"]["usage"]
    peak=sum(usage.get(k,0) for k in ("cacheRead","cacheWrite","input"))
    passed=(all(checks.values()) and all(references.values()) and 254000<=peak<=262144
            and all(p["status"]==p["tools"]==p["compactions"]==0 for p in phases.values()))
    result=dict(label=label,peak_input=peak,checks=checks,citations=references,phases=phases,passed=passed,
                attachment_sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),
                session_prefix_sha256=hashlib.sha256(history.encode()).hexdigest())
    (dest/"catalog-recall-score.json").write_text(json.dumps(result,indent=2)+"\n")
    print(label,peak,checks,references,"cached",usage.get("cacheRead"),"read",usage.get("input"),flush=True)
    return passed

if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        repo, history, snap, _ = prepare()
        print("Source bytes", snap.stat().st_size, "session entries", len(history.splitlines()))
    else:
        assert len(sys.argv)==2 and re.fullmatch(r"[a-z0-9-]+",sys.argv[1])
        raise SystemExit(0 if run(sys.argv[1]) else 1)
