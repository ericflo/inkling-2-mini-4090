#!/usr/bin/env python3
"""Start an isolated server, measure fresh requests, and release the GPU afterward."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

def gpu_clock_counters():
    try:
        stats = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=5, stderr=subprocess.DEVNULL)
        values = ET.fromstring(stats).find("gpu/clocks_event_reasons_counters")
        return {v.tag.removeprefix("clocks_event_reasons_counters_"): int(v.text.split()[0])
                for v in values if v.text and v.text.endswith(" us")} if values is not None else {}
    except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError):
        return {}


root = Path(__file__).resolve().parent
os.chdir(root)
(root / "logs" / "round2").mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("label")
p.add_argument("targets", type=int, nargs="+")
p.add_argument("--seed", default=19, type=int)
p.add_argument(
    "--ingest", choices=["attachment", "reads", "recall"], default="attachment"
)
p.add_argument(
    "--tool-turns",
    action="store_true",
    help="measure short follow-up latency on a growing source review",
)
p.add_argument(
    "--pi-replay",
    action="store_true",
    help="replay a captured Pi session with identical tool turns",
)
p.add_argument(
    "--sample-check",
    action="store_true",
    help="check greedy and seeded sampled speculation",
)
p.add_argument("--full-repair-replay", action="store_true", help="replay every recorded API request of a real Pi repository repair")
p.add_argument("--branch-control", choices=["tools", "no-tools", "both"], help="run a fresh-engine single-catalog control for alternating Pi histories")
p.add_argument("--pi-catalog-recall", action="store_true", help="score tool-free source recall after a read-only Pi tool catalog at 255k or more")
p.add_argument("--pi-explore", action="store_true", help="run the real llama.cpp navigation task in Pi")
p.add_argument("--compact-tools", action="store_true", help="ask Pi to bound individual read sizes near the window")
p.add_argument("--same-attachment-as", help="reuse the attachment path from a byte-identical previous exploration")
p.add_argument("--direct-read", action="store_true", help="isolate attachment recall and one live source read")
p.add_argument("--local-rename", action="store_true", help="test a local change visible only in the attachment")
p.add_argument("--bounded-source", action="store_true", help="truncate the last source file to fit the requested budget")
p.add_argument("--edge-pair", action="store_true", help="use the bounded near-window pair of repository questions")
p.add_argument("--ordinary-launch",action="store_true")
p.add_argument("--minimum-peak", type=int)
p.add_argument("--reserve-tokens", type=int)
p.add_argument("--sample-reference", help="compare to an earlier sampling check")
p.add_argument(
    "--pi",
    action="store_true",
    help="run real Pi codebase task using production caches",
)
p.add_argument("--task", choices=["lookup", "code"], default="lookup")
p.add_argument("--output", type=int, default=2048)
p.add_argument(
    "--continue-code",
    action="store_true",
    help="follow each lookup with a cached coding request",
)
args = p.parse_args()
if args.pi or args.pi_explore or args.pi_catalog_recall:
    changes=("THINKING","INKLING_REPLY_TOKENS","INKLING_PI_TOOL_BYTES","INKLING_PI_ANSWER_RESERVE","INKLING_PI_FINISH_RESERVE","INKLING_PI_CATALOG_HISTORY")
    if any(os.environ.get(name) for name in changes) or args.compact_tools or args.reserve_tokens is not None:
        p.exit(2,"Live Pi benchmarks use stock generation, compaction, prompt and tool behavior.\n")
if args.continue_code and (args.pi or args.task != "lookup"):
    p.error("--continue-code requires a lookup trial")
if not args.label.replace("-", "").replace("_", "").isalnum():
    p.error("label must use letters, digits, dashes or underscores")
port = int(os.environ.get("PORT", "0"))
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    port = s.getsockname()[1]
env = dict(os.environ, PORT=str(port), HOST="127.0.0.1", PYTHONUNBUFFERED="1")
env["INKLING_ENGINE_LOG"] = str(root / "logs" / f"{args.label}.engine.log")
env["REQUEST_LOG"] = str(root / "logs" / f"{args.label}.requests.jsonl")
command = ["./run.sh"]
if not (args.pi or args.pi_explore or args.pi_catalog_recall or args.full_repair_replay or args.continue_code or args.tool_turns or args.pi_replay or args.branch_control):
    env["COLD_BENCH"] = "1"
print(
    args.label,
    {
        k: env[k]
        for k in ("ENGINE", "CTX", "KV", "CHUNK", "DRAFT", "VRAM_BUDGET")
        if k in env
    },
    flush=True,
)
with (
    open(f"logs/{args.label}.server.log", "w") as log,
    open(f"logs/{args.label}.gpu.csv", "w") as gpu,
):
    catalogue = Path(env["STRATA_PREFIX_CACHE_DIR"]) if env.get("INKLING_DISK_PREFIX_ROLE") in {"write","both"} and env.get("STRATA_PREFIX_CACHE_DIR") else None
    prior_indices = set(catalogue.glob("*.idx")) if catalogue else set()
    counters_start = gpu_clock_counters()
    file_pages={}
    track_pages=env.get("INKLING_PROFILE_HOST_RAM")=="1" or bool(env.get("INKLING_WEIGHT_IO"))
    if track_pages:
        from tuning.file_residency import snapshot
        model_file=env.get("INKLING_GGUF",root/"models/Inkling-2-Mini-NVFP4-XL.gguf")
        file_pages["before_launch"]=snapshot(model_file,env.get("STRATA_PREFIX_CACHE_DIR"))
    server_started_at=time.time()
    server_started=time.monotonic()
    server = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )
    memory_done = None
    if env.get("INKLING_PROFILE_HOST_RAM") == "1":
        from tuning.host_memory import watch
        memory_done = watch(server.pid, root / "logs" / (args.label + ".host-memory.json"))
    smi = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,memory.used,power.draw,utilization.gpu,temperature.gpu,clocks.sm",
            "--format=csv,nounits",
            "-l",
            "2",
        ],
        stdout=gpu,
    )
    try:
        for _ in range(600):
            if server.poll() is not None:
                raise SystemExit(
                    f"{args.label}: server exited {server.returncode}, see {log.name}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/v1/models", timeout=1
                ) as r:
                    if "data" in json.load(r):
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("readiness timed out")
        server_ready_s=time.monotonic()-server_started
        if track_pages:
            file_pages["at_ready"]=snapshot(model_file,env.get("STRATA_PREFIX_CACHE_DIR"))
        # The launcher resolves presets and then execs the HTTP server. Capture its
        # actual public tuning switches, including defaults applied by run.sh.
        settings = {
            "PROFILE",
            "TUNING",
            "THINKING",
            "INKLING_DISK_PREFIX_ROLE",
            "INKLING_DISK_PREFIX_MAP",
            "INKLING_DISK_PREFIX_DIGEST",
            "INKLING_DISK_PREFIX_STAGE_MIB",
            "INKLING_DISK_PREFIX_UPLOAD_MIB",
            "INKLING_DISK_PREFIX_READERS",
            "INKLING_PACKED_SINGLE_MMVF",
            "INKLING_PREFILL_STATE_ONLY",
            "INKLING_WEIGHT_IO",
            "INKLING_FA2_GRAPH_SLOT",
            "INKLING_BENCH_TOKEN_TAPE",
            "INKLING_PROFILE_HOST_RAM",
            "INKLING_FA2_QUALITY_PLUGIN",
            "INKLING_FA2_LAYER_MASK",
            "INKLING_FA2_RETAIN_SLOT",
            "ENGINE",
            "CTX",
            "KV",
            "CHUNK",
            "DRAFT",
            "VRAM_BUDGET",
            "INKLING_FAR_FA",
            "INKLING_SAGE",
            "INKLING_FA_STRIPE",
            "INKLING_SAGE_SPLITS",
            "INKLING_SAGE_DIRECT",
            "INKLING_FA_TILE",
            "INKLING_COMPACT_MMQ",
            "INKLING_MMQ_J",
            "INKLING_PROMPT_CTRL",
            "INKLING_LIVE_CKPT",
            "INKLING_TOOL_ATTN",
            "INKLING_DEVICE_SAMPLE",
            "INKLING_DEVICE_VERIFY",
            "INKLING_LOOKUP_DRAFT",
            "INKLING_LOOKUP_MULTIPLE",
            "INKLING_LAZY_DRAFT",
            "INKLING_DRAFT_GRAPH",
            "INKLING_DRAFT_Q8",
            "INKLING_DRAFTER",
            "INKLING_GGUF",
            "INKLING_PACK_PROJ",
            "INKLING_STEADY_DRAFT",
            "INKLING_BATCH_VERIFY",
            "INKLING_REPLAY_TEMPERATURE",
            "INKLING_SITU_MMQ",
            "INKLING_HOT_LOOPS",
            "INKLING_BRANCH_MIB",
            "INKLING_SUFFIX_DRAFT",
            "INKLING_VERIFY_TILE",
            "INKLING_TRIM_PREFILL",
            "INKLING_MMA_VERIFY",
            "INKLING_FUSED_ROLLBACK",
            "INKLING_VERIFY_BUCKET",
            "INKLING_BULK_BACKEND",
            "INKLING_SPEC_TIMINGS",
            "INKLING_BRANCH_SWAP",
            "INKLING_BRANCH_PIN",
            "INKLING_BRANCH_PAGES",
            "INKLING_DRAFT_IO",
            "INKLING_DRAFT_VOCAB",
            "INKLING_COMMIT_GRAPH",
            "INKLING_SHARE_CTRL",
            "INKLING_SLIDING_STAGE",
            "INKLING_SEED_DRAFT",
            "INKLING_INDEXED_DRAFT",
            "INKLING_PI_FIXED_CHECKOUT",
            "INKLING_PI_CATALOG_HISTORY",
            "INKLING_PI_TRACE_DIR",
            "INKLING_PACKED_HEAD",
            "INKLING_HEAD_WARPS",
            "INKLING_PROMPT_PLAN",
            "INKLING_EXE",
            "INKLING_DRAFT_DEPTH_TRACE",
            "INKLING_DRAFT_DEPTH_EXPLORE",
            "INKLING_DRAFT_DEPTH_MODEL",
            "INKLING_DRAFT_INPUTS",
            "INKLING_DRAFT_COLUMNS",
            "INKLING_MOE_ROWS",
            "INKLING_EXPERT_ROW_BAND",
            "INKLING_MARKOV_FUSED",
            "INKLING_MARKOV_CAPTURE_DIR",
            "INKLING_DRAFT_SCORE_GAP",
            "INKLING_LITERAL_SCAN",
            "INKLING_TOOL_NAME_INDEX",
            "INKLING_PAGE_LAYOUT",
            "INKLING_PAGE_SPLIT",
            "INKLING_PREFILL_TIMELINE",
            "INKLING_PROMPT_FINISH",
            "INKLING_VERIFY_BACKEND",
            "INKLING_PI_TOOL_BYTES",
            "INKLING_PI_ANSWER_RESERVE",
            "INKLING_PI_FINISH_RESERVE",
            "INKLING_SAGE_PV_HALF",
            "INKLING_MARLIN_PREFILL_PLUGIN",
            "INKLING_MARLIN_PREFILL_DATA",
            "INKLING_VERIFY_WORKSPACE_MIB",
            "INKLING_BRANCH_TOUCH_MIB",
            "INKLING_SHARED_PROMPT",
            "INKLING_Q8_SAMPLE_DIR",
            "INKLING_TOOL_SPLITS",
            "INKLING_TOOL_STRIPE",
            "INKLING_TOOL_GEOMETRY",
            "INKLING_GRAPH_VRAM_LOG",
            "INKLING_VIRTUAL_KV_ROWS",
            "INKLING_SAGE_KEY_WARPS",
            "INKLING_TOOL_KEY_WARPS",
            "INKLING_PACKED_MMA",
            "INKLING_HEAD_EXP_BITS",
            "INKLING_DRAFT_COLUMN_MAP",
            "INKLING_DRAFT_COLUMN_BUDGET",
            "INKLING_PROPOSAL_OVERLAP",
            "INKLING_SAGE_MERGE",
            "INKLING_STRIPE_PIPELINE",
            "INKLING_PREFILL_BANDS",
            "INKLING_SPLIT_ARGMAX",
            "INKLING_REPLY_TOKENS",
            "INKLING_EXTEND_DRAFT",
            "INKLING_STACK_ROWS",
            "XOLOTL_INKLING_DECATTN_MAXSPLIT",
            "INKLING_SAGE_GEOMETRY",
            "INKLING_SAGE_PAIRS",
            "INKLING_EXPERT_LRU",
            "XOLOTL_DSPARK_WINDOW",
            "XOLOTL_DSPARK_TAU",
            "XOLOTL_DSPARK_MAXD",
            "XOLOTL_DSPARK_ADAPT",
        }
        entries = Path(f"/proc/{server.pid}/environ").read_bytes().split(b"\0")
        resolved = {}
        for entry in entries:
            key, _, value = entry.partition(b"=")
            if key.decode(errors="replace") in settings:
                resolved[key.decode()] = value.decode()
        manifest = {"command": sys.argv[1:], "settings": resolved, "server_started_at":server_started_at, "server_ready_s":round(server_ready_s,3),"file_pages":file_pages}
        executable = Path(resolved.get("INKLING_EXE", root / "build-serving/xolotl-inkling"))
        if executable.is_file() and resolved.get("ENGINE", "xolotl") == "xolotl" and not resolved.get("PROFILE", "").startswith("native"):
            import hashlib
            with executable.open("rb") as binary:
                manifest["engine_sha256"] = hashlib.file_digest(binary,"sha256").hexdigest()
        (root / "logs" / f"{args.label}.config.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        for i, target in enumerate(args.targets):
            if args.full_repair_replay:
                subprocess.run([sys.executable, "tuning/repair_replay.py", "--port",str(port),"--label",args.label], env=env, check=True)
                continue
            elif args.pi_catalog_recall:
                subprocess.run([sys.executable, "tuning/pi_catalog_recall.py", args.label],
                               env=dict(env, INKLING_URL=f"http://127.0.0.1:{port}/v1"), check=True)
                continue
            elif args.pi_explore:
                cmd = [sys.executable, "tuning/pi_explore.py", "--label", args.label, "--tokens", str(target)]
                if args.ordinary_launch:
                    cmd.append("--ordinary-launch")
                if args.compact_tools:
                    cmd.append("--compact-tools")
                if args.same_attachment_as:
                    cmd += ["--same-attachment-as", args.same_attachment_as]
                if args.direct_read:
                    cmd.append("--direct-read")
                if args.local_rename:
                    cmd.append("--local-rename")
                if args.bounded_source:
                    cmd.append("--bounded-source")
                if args.edge_pair:
                    cmd.append("--edge-pair")
                if args.minimum_peak is not None:
                    cmd += ["--minimum-peak", str(args.minimum_peak)]
                if args.reserve_tokens is not None:
                    cmd += ["--reserve-tokens", str(args.reserve_tokens)]
                subprocess.run(cmd, env=dict(env, INKLING_URL=f"http://127.0.0.1:{port}/v1"), check=True)
                continue
            if args.branch_control:
                subprocess.run([
                    sys.executable, "tuning/branch_replay.py", "--port", str(port),
                    "--label", args.label, "--alternate", "--catalog", args.branch_control,
                ], env=env, check=True)
                continue
            if args.pi_replay:
                subprocess.run(
                    [
                        sys.executable,
                        "tuning/pi_replay.py",
                        "--port",
                        str(port),
                        "--label",
                        args.label,
                    ],
                    env=env,
                    check=True,
                )
                continue
            if args.sample_check:
                options = (
                    ["--reference", args.sample_reference]
                    if args.sample_reference
                    else []
                )
                subprocess.run(
                    [
                        sys.executable,
                        "tuning/spec_parity.py",
                        "--port",
                        str(port),
                        "--label",
                        args.label,
                        *options,
                    ],
                    env=env,
                    check=True,
                )
                continue
            if args.tool_turns:
                subprocess.run(
                    [
                        sys.executable,
                        "tuning/tool_turns.py",
                        "--port",
                        str(port),
                        "--tokens",
                        str(target),
                        "--label",
                        args.label,
                    ],
                    env=env,
                    check=True,
                )
                continue
            if args.pi:
                subprocess.run(
                    [
                        sys.executable,
                        "pi-bench.py",
                        "--tokens",
                        str(target),
                        "--label",
                        args.label,
                        "--ingest",
                        args.ingest,
                    ],
                    env=dict(env, INKLING_URL=f"http://127.0.0.1:{port}/v1"),
                    check=True,
                )
                continue
            labels = [args.label]
            if args.continue_code:
                labels.append(args.label + "-warm-code")
            for label in labels:
                cmd = [
                    sys.executable,
                    "bench.py",
                    "--tokens",
                    str(target),
                    "--seed",
                    str(args.seed + i),
                    "--port",
                    str(port),
                    "--label",
                    label,
                    "--task",
                    args.task,
                    "--output",
                    str(args.output),
                ]
                if label != args.label:
                    cmd += ["--after", args.label]
                result = subprocess.run(
                    cmd, check=True, text=True, stdout=subprocess.PIPE, timeout=3600
                )
                with open("logs/results.jsonl", "a") as out:
                    out.write(result.stdout)
                row = json.loads(result.stdout)
                print(row["usage"], row["timings"], row["retrieved"], flush=True)
                if not row["in_order"]:
                    raise SystemExit(
                        f"{args.label}: retrieval failed, see logs/results.jsonl"
                    )
    finally:
        write_error = None
        # Durability has its own clock. A failing Pi score still leaves a valid
        # first request and its asynchronous snapshot must be allowed to commit.
        if catalogue and server.poll() is None:
            engine_log=Path(env["INKLING_ENGINE_LOG"])
            captured=engine_log.is_file() and "Inkling disk prefix captured " in engine_log.read_text(errors="replace")
            if captured:
                start=time.monotonic()
                while not (set(catalogue.glob("*.idx"))-prior_indices) and time.monotonic()-start<120 and server.poll() is None:
                    time.sleep(.2)
                if set(catalogue.glob("*.idx"))-prior_indices:
                    print(f"Persistent index committed; shutdown wait {time.monotonic()-start:.2f} s",flush=True)
                else:
                    write_error="Engine stopped or timed out before its captured prefix was committed"
                    print(write_error,file=sys.stderr,flush=True)
        if memory_done:
            memory_done()
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(8)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        smi.terminate()
        smi.wait()
        counters_end = gpu_clock_counters()
        if counters_start and counters_end:
            clock_us = {key: counters_end[key] - val for key, val in counters_start.items()
                        if key in counters_end and counters_end[key] >= val}
            (root / "logs" / f"{args.label}.clock-reasons.json").write_text(
                json.dumps(clock_us, indent=2) + "\n"
            )

        if write_error and sys.exc_info()[0] is None:
            raise RuntimeError(write_error)
