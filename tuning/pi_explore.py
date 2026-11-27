#!/usr/bin/env python3
"""Exercise read-only Pi code navigation in a second repository at near-full context."""

import argparse
import json
import os
import random
import re
import secrets
import subprocess
import time
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "vendor/llama-pinned"
TASK = """Investigate how this checkout's llama-server reuses a prompt. The attached
source index contains code excerpts for orientation. Use your read-only repository tools to
inspect the implementations and answer the following from this exact checkout.

1. What are the defaults for prompt caching, minimum KV-shift chunk length, and slot
prompt similarity? Which environment variable backs the command-line minimum chunk length?
2. When deciding slot eligibility, what is the similarity denominator? How many cached
tokens does the RAM prompt cache require a candidate to retain as a fraction of its own
prompt? Report that threshold.
3. What two conditions allow reuse of non-prefix chunks? When a request completely
matches the cached prompt, how many prompt tokens must still be evaluated?

Return one JSON object. Use keys cache_prompt (boolean), minimum_chunk (integer),
slot_similarity (number), chunk_env (string), similarity_denominator (C++ expression),
keep_fraction (number), shift_capability (C++ function name), excluded_media_flag
(C++ member name), and exact_match_evaluations (integer). Add citations as an array
of repository-relative path:line strings pointing to the actual definitions, options
and reuse logic, with at least one citation for each numbered question."""
# One nearby actual source line must support each of four separate parts of the trace.
EVIDENCE = {
    "defaults": ("common/common.h", "bool    cache_prompt"),
    "cli": ("common/arg.cpp", "LLAMA_ARG_CACHE_REUSE"),
    "slot": ("tools/server/server-context.cpp", "float(lcp_len) / task.tokens.size()"),
    "ram": ("tools/server/server-task.cpp", "f_keep_cur < 0.25f"),
    "shift": ("tools/server/server-context.cpp", "!slot.prompt.tokens.has_mtmd;"),
}
ANSWER_PATHS = {x[0] for x in EVIDENCE.values()}


EDGE_TASK = """The beginning of the attached source index contains a declaration for an
expert cache. From that declaration, give the class name and the name of the member
function that returns the slot map. Then use a repository tool to open the registration
of --cache-reuse in common/arg.cpp, around lines 3629–3641. Give the full environment
variable name and the C++ field assigned by the option. Return a compact JSON object
with string keys cache_class, slot_method, option_env, and option_field. Include a
citations array with path:line locations for the method and the option registration."""


def build_snapshot(out, target, bounded=False, renamed=None):
    tokenizer = Tokenizer.from_file(str(ROOT / "models/official/tokenizer.json"))
    paths = [
        path
        for name in ("common", "src", "tools/server")
        for path in (REPO / name).rglob("*")
        if path.suffix in {".c", ".cpp", ".h"}
        and path.stat().st_size < 110_000
        and path.relative_to(REPO).as_posix() not in ANSWER_PATHS
    ]
    paths.sort()
    random.Random(241).shuffle(paths)
    sections = []
    count = 0
    for path in paths:
        relative = path.relative_to(REPO).as_posix()
        content = path.read_text()
        if renamed and relative == "src/llama-moe-cache.h":
            if len(sections) or content.count("get_slot_map(") != 1:
                raise ValueError("the local rename must occur once in the first attached source file")
            content = content.replace("get_slot_map(", renamed + "(")
        section = f"\n--- {relative} ---\n" + content
        encoded = tokenizer.encode(section, add_special_tokens=False)
        if bounded and len(encoded.ids) > target - count:
            end = encoded.offsets[target - count - 1][1]
            sections.append(section[:end])
            count = target
            break
        sections.append(section)
        count += len(encoded.ids)
        if count >= target:
            break
    if count < target:
        raise ValueError(f"only {count:,} source tokens available")
    source = "".join(sections)
    out.write_text(source)
    if bounded:
        count = len(tokenizer.encode(source, add_special_tokens=False).ids)
    return len(sections), count


def score(events, edge=False, renamed=None):
    calls, usage, text = [], [], ""
    for e in events:
        if e.get("type") == "tool_execution_start":
            calls.append(e.get("toolName"))
        m = e.get("message", {})
        if e.get("type") == "message_end" and m.get("role") == "assistant":
            u = m.get("usage") or {}
            usage.append(sum(u.get(k, 0) for k in ("input", "cacheRead", "cacheWrite")))
            text = "".join(
                c.get("text", "")
                for c in m.get("content", [])
                if c.get("type") == "text"
            )
    answer = {}
    for match in re.finditer(r"\{", text):
        try:
            item, _ = json.JSONDecoder().raw_decode(text[match.start() :])
        except ValueError:
            continue
        if isinstance(item, dict) and ("cache_class" if edge else "cache_prompt") in item:
            answer = item
            break
    expected = {
        "cache_prompt": True,
        "minimum_chunk": 0,
        "slot_similarity": 0.1,
        "chunk_env": "LLAMA_ARG_CACHE_REUSE",
        "keep_fraction": 0.25,
        "shift_capability": "llama_memory_can_shift",
        "exact_match_evaluations": 1,
    }
    if edge:
        expected = {
            "cache_class": "llama_moe_cache",
            "slot_method": renamed or "get_slot_map",
            "option_env": "LLAMA_ARG_CACHE_REUSE",
            "option_field": "params.n_cache_reuse",
        }
    checks = {
        k: type(answer.get(k)) is type(v) and answer.get(k) == v
        for k, v in expected.items()
    }
    if not edge:
        checks["similarity_denominator"] = "task.tokens.size()" in str(
            answer.get("similarity_denominator", "")
        ).replace(" ", "")
        checks["excluded_media_flag"] = str(answer.get("excluded_media_flag", "")).endswith(
            "has_mtmd"
        )
    refs = []
    for citation in answer.get("citations", []):
        if isinstance(citation, str):
            match = re.search(r"([\w./-]+):([0-9]+)(?:-([0-9]+))?", citation)
            if match:
                refs.append(
                    (
                        match[1].removeprefix("./"),
                        int(match[2]),
                        int(match[3] or match[2]),
                    )
                )
    evidence = {}
    anchors = {
        "early_source": ("src/llama-moe-cache.h", "ggml_tensor * get_slot_map"),
        "cli": EVIDENCE["cli"],
    } if edge else EVIDENCE
    for key, (path, needle) in anchors.items():
        lines = (REPO / path).read_text().splitlines()
        matches = [i for i, s in enumerate(lines, 1) if needle in s]
        if len(matches) != 1:
            raise ValueError(
                f"Citation anchor must identify one location in {path}: {needle!r}"
            )
        line = matches[0]
        evidence[key] = any(
            p == path and lo - 12 <= line <= hi + 12 and hi - lo <= 60
            for p, lo, hi in refs
        )
    completed_reads = {
        e.get("toolCallId") for e in events
        if e.get("type") == "tool_execution_end" and e.get("isError") is False
    }
    return {
        "answer": answer,
        "checks": checks,
        "evidence": evidence,
        "tool_calls": calls,
        "peak_input": max(usage, default=0),
        "first_input": usage[0] if usage else 0,
        "input_tokens_by_call": usage,
        "compactions": sum(
            e.get("type") in {"compaction_end", "auto_compaction_end"}
            and bool(e.get("result")) and not e.get("aborted") for e in events
        ),
        "compaction_attempts": sum(e.get("type") in {"compaction_start", "auto_compaction_start"} for e in events),
        "opened_option_file": any(
            e.get("type") == "tool_execution_start" and e.get("toolName") == "read"
            and e.get("toolCallId") in completed_reads
            and str((e.get("args") or {}).get("path", "")).endswith("common/arg.cpp")
            for e in events
        ),
        "final_text": text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--tokens", default=221000, type=int)
    parser.add_argument("--compact-tools", action="store_true", help="ask Pi to limit individual tool reads near the context ceiling")
    parser.add_argument("--same-attachment-as", help="reuse a previous benchmark's attachment pathname after verifying its contents")
    parser.add_argument("--direct-read", action="store_true", help="isolate early recall and one instructed live source read")
    parser.add_argument("--local-rename", action="store_true", help="check recall of a private working-tree change in the first source file")
    parser.add_argument("--ordinary-launch",action="store_true",help="use only print and JSON output flags, including ordinary repository instructions")
    parser.add_argument("--bounded-source", action="store_true", help="truncate the last attachment at the requested token budget")
    parser.add_argument("--edge-pair", action="store_true", help="bound the source attachment and check its first file plus a tool lookup")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reserve-tokens", type=int, help="set the compaction reserve for this isolated Pi run")
    parser.add_argument("--minimum-peak", type=int, help="require at least this many input tokens on a model call")
    args = parser.parse_args()
    limit = 259_000 if args.edge_pair or args.bounded_source else 240_000
    if not re.fullmatch(r"[\w-]+", args.label) or not 10_000 <= args.tokens <= limit:
        parser.error(
            f"use a simple label and a source budget between 10,000 and {limit:,} tokens"
        )
    if args.reserve_tokens is not None and not 256 <= args.reserve_tokens < 262144:
        parser.error("reserve-tokens must fit the model window")
    if args.minimum_peak is not None and not args.tokens <= args.minimum_peak < 262144:
        parser.error("minimum-peak must be at least the source budget and below the model window")
    if args.direct_read and not args.edge_pair:
        parser.error("--direct-read requires --edge-pair")
    if args.local_rename and not args.edge_pair:
        parser.error("--local-rename requires --edge-pair")
    dest = ROOT / "logs" / args.label
    dest.mkdir(exist_ok=True)
    snap = dest / "source-index.txt"
    renamed = None
    if args.local_rename:
        fixture = dest / "local-rename.txt"
        if not fixture.exists():
            fixture.write_text("get_slot_map_" + secrets.token_hex(4) + "\n")
        renamed = fixture.read_text().strip()
    files, count = build_snapshot(snap, args.tokens, args.edge_pair or args.bounded_source, renamed)
    if args.same_attachment_as:
        if not re.fullmatch(r"[\w-]+",args.same_attachment_as):
            parser.error("use a benchmark label for --same-attachment-as")
        reference=ROOT/"logs"/args.same_attachment_as/"source-index.txt"
        if not reference.is_file() or reference.read_bytes()!=snap.read_bytes():
            parser.error("the previous attachment must have identical source bytes")
        snap=reference
    print(
        f"Attached {files} source files, {count:,} tokens before chat formatting",
        flush=True,
    )
    if args.prepare_only:
        return
    if args.reserve_tokens is not None:
        state = dest / "pi-state"
        state.mkdir(exist_ok=True)
        settings_file = state / "settings.json"
        settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
        settings.setdefault("compaction", {})["reserveTokens"] = args.reserve_tokens
        settings_file.write_text(json.dumps(settings, indent=2) + "\n")
    command = [
        str(ROOT / "pi.sh"),
        "--offline",
        "--no-session",
        "--no-context-files",
        "--no-extensions",
        "--no-skills",
        "--no-mcp",
        "--no-prompt-templates",
        "--no-approve",
        *([] if args.label.startswith("r3-stock-pi-") else ["--tools", "read,grep,find,ls"]),
        "--mode",
        "json",
        "-p",
        "@" + str(snap),
        (EDGE_TASK if args.edge_pair else TASK) + (
            "\nThe attached working tree has a local rename in the first declaration. "
            "Read its member name from the attachment, including the full suffix. The checkout "
            "on disk still has the old getter. For option_field, copy the literal assignment target, "
            "including the object and member, from the checkout."
            if renamed else ""
        ) + (
            "\nUse the read tool with path common/arg.cpp, offset 3629 and limit 14. "
            "After that lookup return the JSON. The local getter is only in the attached first file."
            if args.direct_read else ""
        ) + (
            "\nOnly a few thousand tokens remain for tool results and your answer. Use scoped grep "
            "with small result limits and read at most 24 lines per call. Return your JSON once "
            "you have checked the five relevant definitions." if args.compact_tools else ""
        ),
    ]
    runtime_env=dict(os.environ,PI_OFFLINE="1",PI_CODING_AGENT_DIR=str(dest/"pi-state"))
    if args.ordinary_launch:
        if not args.label.startswith("r3-ordinary-pi-") or any((args.compact_tools,args.edge_pair,args.local_rename,args.direct_read,args.reserve_tokens)):
            parser.error("an ordinary-launch test requires its independent label and the unchanged exploration task")
        command=[str(ROOT/"pi.sh"),"--mode","json","-p","@"+str(snap),TASK]
        runtime_env=dict(os.environ,PI_CODING_AGENT_DIR=str(dest/"pi-state"))
    started = time.monotonic()
    with (
        (dest / "events.jsonl").open("w") as stdout,
        (dest / "stderr.log").open("w") as stderr,
    ):
        run = subprocess.run(
            command,
            check=False,
            cwd=REPO,
            env=runtime_env,
            stdout=stdout,
            stderr=stderr,
            timeout=1200,
        )
    elapsed = time.monotonic() - started
    events = [
        json.loads(s) for s in (dest / "events.jsonl").read_text().splitlines() if s
    ]
    result = score(events, args.edge_pair, renamed)
    if renamed:
        result["expected_attachment_method"] = renamed
    result.update(
        ordinary_launch=args.ordinary_launch,
        seconds=round(elapsed, 2),
        exit=run.returncode,
        source_files=files,
        source_tokens=count,
        requested_minimum_peak=args.minimum_peak or args.tokens,
        compaction_reserve=args.reserve_tokens,
        reply_allowance=os.environ.get("INKLING_REPLY_TOKENS"),
    )
    (dest / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k not in {"answer", "final_text"}})
    if not (
        run.returncode == 0
        and all(result["checks"].values())
        and result["peak_input"] >= (args.minimum_peak or args.tokens)
        and all(result["evidence"].values())
        and (not args.edge_pair or (result["opened_option_file"] and result["compactions"] == 0))
        and result["tool_calls"]
    ):
        raise SystemExit(
            "Some navigation checks failed; the full answer and evidence are in score.json"
        )


if __name__ == "__main__":
    main()
