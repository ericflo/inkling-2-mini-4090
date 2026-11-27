#!/usr/bin/env python3
"""Run Pi on a fresh real checkout with a seeded metric bug and long real source context."""

import argparse
import atexit
import fcntl
import importlib.util
import io
import json
import os
import random
import re
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tokens", type=int, default=131072)
p.add_argument(
    "--ingest", choices=["attachment", "reads", "recall"], default="attachment"
)
p.add_argument("--label", default="pi")
a = p.parse_args()
if not a.label.replace("-", "").replace("_", "").isalnum():
    p.error("label must use letters, digits, dashes or underscores")
base = Path(tempfile.mkdtemp(prefix=a.label + "-", dir=root / "logs"))
repo = base / "repo"
# Pi includes its real working directory in the prompt. For paired trials keep that path
# identical while preserving each run's fresh checkout, edits and session in its own log.
if os.environ.get("INKLING_PI_FIXED_CHECKOUT") == "1":
    checkout_lock = (root / "logs/round3/repair-checkout.lock").open("a")
    fcntl.flock(checkout_lock, fcntl.LOCK_EX)
    repo = root / "logs/round3/repair-checkout"
    if repo.exists():
        survivor = Path(tempfile.mkdtemp(prefix="interrupted-repair-", dir=root / "logs"))
        repo.rename(survivor / "repo")
    repo.mkdir()
    atexit.register(repo.rename, base / "repo")
else:
    repo.mkdir()
archive = subprocess.check_output(
    ["git", "-C", root / "vendor/ninfer", "archive", "HEAD"]
)
with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
    tar.extractall(repo, filter="data")
probe = repo / "scripts/prefill_probe.py"
good = 'tokens = result.get("computed_prefill_tokens") or 0'
bad = 'tokens = result.get("prompt_tokens") or 0'
src = probe.read_text()
assert src.count(good) == 1
probe.write_text(src.replace(good, bad))

# A real @file attachment, as in a repository export. Leave the benchmark driver and
# its log producer out so the client must consult the working checkout to repair it.
files = [
    f
    for f in sorted((repo / "src").rglob("*"))
    if f.suffix in (".cpp", ".h", ".cu", ".cuh")
    and f.name != "request_log.cpp"
    and f.stat().st_size <= 75000
]
random.Random(35).shuffle(files)
tok = Tokenizer.from_file(str(root / "models/official/tokenizer.json"))
prompt = """Investigate this checkout's prefill throughput report. On a partially cached prompt it
reports an inflated rate. The attachment is a source snapshot for orientation. Trace the real
server request_done record to its Python reporting consumer in the checkout. Fix the reporting
bug in that consumer. Add test_prefill_rate.py at the checkout root, with at least two unittest
cases covering a partial cache hit and zero prefill duration. Run the tests using python3.
Write FINDINGS.md naming the producer and consumer source paths, the correct numerator and
denominator, and the source path and value of the engine's KV page size in tokens.
Keep the production change focused. Finish with the test result."""
env = dict(os.environ, PI_CODING_AGENT_DIR=str(base / "pi-state"), PI_OFFLINE="1")
base_cmd = [
    str(root / "pi.sh"),
    "--offline",
    "--no-session",
    "--no-context-files",
    "--no-extensions",
    "--no-skills",
    "--no-mcp",
    "--no-prompt-templates",
    "--no-approve",
    "--tools",
    "read,edit,write,bash",
    "--mode",
    "json",
    "-p",
]
if os.environ.get("INKLING_PI_TRACE_DIR"):
    base_cmd[1:1] = ["-e", str(root / "tuning/pi_trace.ts")]
# A second workload builds its context exclusively through normal Pi read tool calls.
# Continue the same on-disk session across each wave of the code review.
n = 0
waves = []
requested = []
recall_phase = None
if a.ingest in ("reads", "recall"):
    groups = (
        "src/serve/",
        "src/targets/inkling2/",
        "src/core/",
        "src/runtime/engine/",
        "src/ops/kernel/relative_attention",
    )
    candidates = []
    for f in files:
        path = f.relative_to(repo).as_posix()
        if not path.startswith(groups) or f.stat().st_size > 44500:
            continue
        contents = f.read_text()
        if contents.count("\n") < 1700:
            candidates.append((len(tok.encode(contents).ids), path))
    for size, path in sorted(candidates, reverse=True):
        requested.append(path)
        n += size
        if n >= a.tokens:
            break
    if a.ingest == "recall":
        anchors = [
            "src/runtime/engine/continuation_candidate_selection.h",
            "src/ops/sparse_moe/prefill/sparse_moe_prefill_plan.cpp",
            "src/ops/launcher/relative_attention.cu",
        ]
        for anchor in anchors:
            if anchor in requested:
                requested.remove(anchor)
            else:
                n += len(tok.encode((repo / anchor).read_text()).ids)
        requested.insert(1, anchors[0])
        requested.insert(len(requested) // 2, anchors[1])
        requested.append(anchors[2])
    slot = base_cmd.index("--no-session")
    base_cmd[slot : slot + 1] = ["--session", str(base / "review-session.jsonl")]
    file_count = len(requested)
    for i in range(0, len(requested), 4):
        batch = requested[i : i + 4]
        instruction = (
            "We are reviewing this inference server in stages. Use Pi's read tool to inspect "
            "each of these files in full, then briefly describe how their responsibilities "
            "relate. Keep the files available for the next stage.\n" + "\n".join(batch)
        )
        if a.ingest == "recall":
            instruction = (
                "Use the read tool to inspect each of the following files in full. "
                "Keep the source in context for an architectural review. Reply only with Read complete.\n"
                + "\n".join(batch)
            )
        waves.append(base_cmd + [instruction])
    if a.ingest == "recall":
        recall_phase = len(waves)
        cmd = base_cmd.copy()
        at = cmd.index("--tools")
        cmd[at : at + 2] = ["--no-tools"]
        waves.append(
            cmd
            + [
                """From the reviewed source, answer this cross-subsystem review with one JSON object.
Give the numerical priority of RestoreFailed, RollbackConflict and PreflightRejected in continuation miss selection.
Give the exact C++ name of the prefill threshold constant chosen when both routed projections use W8G32_F16S.
Give the maximum number of columns the relative-attention prologue processes per revolution for the Ring codec,
and the required byte alignment of the projection for the prepared R4 or Ring path.
Use these six flat JSON keys: RestoreFailed, RollbackConflict, PreflightRejected, w8_threshold_constant,
ring_write_span, projection_alignment_bytes. Use numbers except for the C++ constant name."""
            ]
        )
    waves.append(
        base_cmd
        + [
            prompt.replace(
                "The attachment is a source snapshot for orientation.",
                "Use the source files already reviewed and inspect the checkout as needed.",
            )
        ]
    )
else:
    sections = []
    for f in files:
        section = f"\n--- {f.relative_to(repo)} ---\n" + f.read_text()
        sections.append(section)
        n += len(tok.encode(section).ids)
        if n >= a.tokens:
            break
    bundle = base / "source-snapshot.txt"
    bundle.write_text("".join(sections))
    file_count = len(sections)
    waves.append(base_cmd + ["@" + str(bundle), prompt])
if n < a.tokens:
    p.error(f"available source has {n} tokens for {a.ingest}, requested {a.tokens}")
print(f"Pi fixture {base.name}, {a.ingest}, about {n} source tokens", flush=True)
t = time.monotonic()
with (base / "events.jsonl").open("w") as out, (base / "pi.stderr").open("w") as err:
    for idx, wave in enumerate(waves):
        if idx == recall_phase:
            with (base / "recall.jsonl").open("w") as trace:
                run = subprocess.run(
                    wave,
                    check=False,
                    cwd=repo,
                    env=env,
                    stdout=trace,
                    stderr=err,
                    timeout=1800,
                )
            out.write((base / "recall.jsonl").read_text())
            out.flush()
        else:
            run = subprocess.run(
                wave,
                check=False,
                cwd=repo,
                env=env,
                stdout=out,
                stderr=err,
                timeout=1800,
            )
        print(f"Pi phase {idx + 1}/{len(waves)} exit={run.returncode}", flush=True)
        if run.returncode:
            break
elapsed = time.monotonic() - t
test = subprocess.run(
    ["python3", "-m", "unittest", "-v", "test_prefill_rate"],
    cwd=repo,
    check=False,
    capture_output=True,
    text=True,
)
(base / "unittest.log").write_text(test.stdout + test.stderr)
spec = importlib.util.spec_from_file_location("prefill_probe", probe)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
record = {
    "event": "request_done",
    "result": {"computed_prefill_tokens": 30, "prompt_tokens": 1000},
    "timings_seconds": {"prefill": 0.5},
}
ran = re.search(r"^Ran (\d+) tests? in", test.stderr, re.MULTILINE)
checks = {
    "partial_cache_rate": mod.prefill_rate(record) == 60,
    "agent_tests": test.returncode == 0 and ran is not None and int(ran[1]) >= 2,
}
record["timings_seconds"]["prefill"] = 0
checks["zero_duration"] = mod.prefill_rate(record) is None
notes = (repo / "FINDINGS.md").read_text() if (repo / "FINDINGS.md").exists() else ""
for term in (
    "src/serve/request_log.cpp",
    "scripts/prefill_probe.py",
    "computed_prefill_tokens",
    "timings_seconds.prefill",
    "src/core/paged_kv_cache.h",
    "64",
):
    checks[term] = term in notes
calls = []
read_paths = set()
turns = []
for line in (base / "events.jsonl").open():
    try:
        e = json.loads(line)
    except ValueError:
        continue
    if e.get("type") == "tool_execution_start":
        calls.append(e.get("toolName"))
        if e.get("toolName") == "read":
            path = Path(e.get("args", {}).get("path", ""))
            read_paths.add(
                path.relative_to(repo).as_posix()
                if path.is_absolute() and path.is_relative_to(repo)
                else path.as_posix()
            )
    m = e.get("message", {})
    if e.get("type") == "message_end" and m.get("role") == "assistant":
        turns.append(
            {
                "usage": m.get("usage"),
                "stop": m.get("stopReason"),
                "error": m.get("errorMessage"),
            }
        )
if recall_phase is not None:
    expected = {
        "RestoreFailed": 7,
        "RollbackConflict": 6,
        "PreflightRejected": 5,
        "w8_threshold_constant": "kSparseMoePrefillW8W8Min",
        "ring_write_span": 1032,
        "projection_alignment_bytes": 8,
    }
    observed = {}
    recall_tools = 0
    for line in (base / "recall.jsonl").read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        recall_tools += event.get("type") == "tool_execution_start"
        message = event.get("message", {})
        if event.get("type") != "message_end" or message.get("role") != "assistant":
            continue
        answer = "".join(
            c.get("text", "")
            for c in message.get("content", [])
            if c.get("type") == "text"
        )
        for match in re.finditer(r"\{", answer):
            try:
                parsed, _ = json.JSONDecoder().raw_decode(answer[match.start() :])
            except ValueError:
                continue
            if isinstance(parsed, dict):
                observed.update(parsed)
    checks["recall_used_no_tools"] = recall_tools == 0
    for k, v in expected.items():
        checks["recall_" + k] = observed.get(k) == v
    (base / "recall-score.json").write_text(
        json.dumps({"expected": expected, "answer": observed}, indent=2) + "\n"
    )
if requested:
    checks["all_manifest_files_read"] = set(requested).issubset(read_paths)
peak = max(
    (
        sum((t["usage"] or {}).get(k, 0) for k in ("input", "cacheRead", "cacheWrite"))
        for t in turns
    ),
    default=0,
)
checks["reported_context_at_depth"] = peak >= a.tokens
result = {
    "label": a.label,
    "ingest": a.ingest,
    "peak_input": peak,
    "read_files": sorted(read_paths),
    "fixture": base.name,
    "source_tokens": n,
    "files": file_count,
    "exit": run.returncode,
    "seconds": round(elapsed, 2),
    "checks": checks,
    "tool_calls": calls,
    "turns": turns,
}
with (root / "logs/pi-results.jsonl").open("a") as out:
    out.write(json.dumps(result) + "\n")
print(json.dumps(result), flush=True)
if run.returncode or not calls or not all(checks.values()):
    raise SystemExit(1)
