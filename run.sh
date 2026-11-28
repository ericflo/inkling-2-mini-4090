#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$PWD
profile=${PROFILE:-pi}
tuning=${TUNING:-auto}
case "$tuning" in auto|manual) ;; *) echo "Unknown TUNING=$tuning" >&2; exit 2;; esac
# The Windows desktop shares this card. Leave room for it on launches with less free VRAM.
free_mib=0
if [[ $profile == long || $profile == max ]] && [[ ${1:-} != --help ]]; then
    reported=$(PATH="$PATH:/usr/lib/wsl/lib" nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || true)
    if [[ $reported =~ ^[0-9]+$ ]]; then free_mib=$reported; fi
fi
case "$profile" in
    agent|pi) engine=xolotl; ctx=262144; kv=q8_0; chunk=2048; draft=0 ;;
    q8-balanced|q8-packed) engine=xolotl; ctx=262144; kv=q8_0; chunk=2048; draft=5 ;;
    q8|q8-seeded) engine=xolotl; ctx=262144; kv=q8_0; chunk=1024; draft=5 ;;
    code) engine=xolotl; ctx=262144; kv=k8v4; chunk=2048; draft=5 ;;
    history) engine=xolotl; ctx=262144; kv=q8_0; chunk=2048; draft=0 ;;
    q4) engine=xolotl; ctx=262144; kv=k4v4; chunk=2048; draft=4 ;;
    native)  engine=native; ctx=163840; kv=rk4v4; chunk=2048; draft=3 ;;
    native-long) engine=native; ctx=262144; kv=rk4v4; chunk=2048; draft=0 ;;
    batched) engine=native; ctx=262144; kv=rk4v4; chunk=256; draft=0 ;;
    max)
        engine=xolotl; ctx=1048576; kv=k4v4; chunk=2048; draft=0; budget=19800
        if (( free_mib >= 22600 )); then chunk=3072; budget=21000; fi
        export VRAM_BUDGET=${VRAM_BUDGET:-$budget} INKLING_HOT_LOOPS=${INKLING_HOT_LOOPS:-1}
        ;;
    long)
        engine=xolotl; ctx=524288; kv=k4v4; chunk=1024; draft=0
        if (( free_mib >= 23100 )); then chunk=2048; fi
        ;;
    *) echo "Unknown PROFILE=$profile" >&2; exit 2 ;;
esac
# Direct engine selection is also used by the tuning harness.
if [[ -n ${ENGINE:-} && $ENGINE != "$engine" ]]; then
    engine=$ENGINE
    if [[ $engine == xolotl ]]; then ctx=262144; kv=k8v4; chunk=1024; draft=0
    else ctx=163840; kv=rk4v4; chunk=2048; draft=3
    fi
fi
export CTX=${CTX:-$ctx} KV=${KV:-$kv} CHUNK=${CHUNK:-$chunk} DRAFT=${DRAFT:-$draft}
# TUNING=manual leaves kernel switches to the caller, useful for matched experiments.
if [[ $engine == xolotl && $tuning == auto ]]; then
    export INKLING_FAR_FA=${INKLING_FAR_FA:-1} INKLING_SAGE=${INKLING_SAGE:-1}
    export INKLING_COMPACT_MMQ=${INKLING_COMPACT_MMQ:-1} INKLING_MMQ_J=${INKLING_MMQ_J:-64}
    export INKLING_PROMPT_CTRL=${INKLING_PROMPT_CTRL:-1}
    case "$profile" in
        agent|pi)
            if [[ $profile == pi ]]; then
                export INKLING_VIRTUAL_KV_ROWS=${INKLING_VIRTUAL_KV_ROWS:-4096}
            fi
            export INKLING_PACK_PROJ=${INKLING_PACK_PROJ:-1}
            export INKLING_SAGE_PAIRS=${INKLING_SAGE_PAIRS:-1} INKLING_SAGE_GEOMETRY=${INKLING_SAGE_GEOMETRY:-1}
            # Reuse both Pi tool catalogs on this host. Memory is prepared on the first long input.
            export INKLING_BRANCH_MIB=${INKLING_BRANCH_MIB:-4608} INKLING_BRANCH_SWAP=${INKLING_BRANCH_SWAP:-1}
            export INKLING_FA_STRIPE=${INKLING_FA_STRIPE:-16384}
            export INKLING_SAGE_SPLITS=${INKLING_SAGE_SPLITS:-1}
            export INKLING_LOOKUP_DRAFT=${INKLING_LOOKUP_DRAFT:-8}
            export INKLING_LOOKUP_MULTIPLE=${INKLING_LOOKUP_MULTIPLE:-1}
            export INKLING_DEVICE_VERIFY=${INKLING_DEVICE_VERIFY:-1}
            ;;
        q8|q8-seeded|q8-balanced|q8-packed)
            if [[ $profile == q8-packed ]]; then
                export INKLING_PACKED_HEAD=${INKLING_PACKED_HEAD:-2}
            fi
            if [[ $profile == q8-balanced || $profile == q8-packed ]]; then
                export INKLING_SLIDING_STAGE=${INKLING_SLIDING_STAGE:-1} INKLING_SAGE_GEOMETRY=${INKLING_SAGE_GEOMETRY:-4}
                export INKLING_BRANCH_MIB=${INKLING_BRANCH_MIB:-4608} INKLING_BRANCH_SWAP=${INKLING_BRANCH_SWAP:-1}
            fi
            if [[ $profile != q8 ]]; then
                export INKLING_SEED_DRAFT=${INKLING_SEED_DRAFT:-1}
                export INKLING_COMMIT_GRAPH=${INKLING_COMMIT_GRAPH:-1} INKLING_DRAFT_IO=${INKLING_DRAFT_IO:-1}
                export INKLING_FUSED_ROLLBACK=${INKLING_FUSED_ROLLBACK:-1} INKLING_SHARE_CTRL=${INKLING_SHARE_CTRL:-1}
                export INKLING_SAGE_PAIRS=${INKLING_SAGE_PAIRS:-1} INKLING_SAGE_GEOMETRY=${INKLING_SAGE_GEOMETRY:-1}
            fi
            export INKLING_DEVICE_VERIFY=${INKLING_DEVICE_VERIFY:-1} INKLING_DRAFT_Q8=${INKLING_DRAFT_Q8:-1}
            export INKLING_PACK_PROJ=${INKLING_PACK_PROJ:-1}
            export INKLING_DRAFTER=${INKLING_DRAFTER:-"$root/models/dspark/dspark-Inkling-2-Mini-Q8.gguf"}
            export XOLOTL_DSPARK_WINDOW=${XOLOTL_DSPARK_WINDOW:-1024} XOLOTL_DSPARK_TAU=${XOLOTL_DSPARK_TAU:-0.35}
            ;;
        code)
            export INKLING_DEVICE_VERIFY=${INKLING_DEVICE_VERIFY:-1} INKLING_DRAFT_Q8=${INKLING_DRAFT_Q8:-1}
            export INKLING_STEADY_DRAFT=${INKLING_STEADY_DRAFT:-1}
            export INKLING_DRAFTER=${INKLING_DRAFTER:-"$root/models/dspark/dspark-Inkling-2-Mini-Q8.gguf"}
            export XOLOTL_DSPARK_WINDOW=${XOLOTL_DSPARK_WINDOW:-1024} XOLOTL_DSPARK_TAU=${XOLOTL_DSPARK_TAU:-0.35}
            ;;
        history)
            export INKLING_LOOKUP_DRAFT=${INKLING_LOOKUP_DRAFT:-5}
            ;;
        q4)
            export XOLOTL_DSPARK_WINDOW=${XOLOTL_DSPARK_WINDOW:-4096} XOLOTL_DSPARK_TAU=${XOLOTL_DSPARK_TAU:-0.45}
            export INKLING_DRAFT_GRAPH=${INKLING_DRAFT_GRAPH:-1}
            ;;
        max)
            export INKLING_FA_STRIPE=${INKLING_FA_STRIPE:-8192} INKLING_EXPERT_LRU=${INKLING_EXPERT_LRU:-8}
            ;;
    esac
    export INKLING_FA_STRIPE=${INKLING_FA_STRIPE:-16384}
    if [[ $profile == pi || $profile == agent || $profile == q8 || $profile == q8-seeded || $profile == q8-balanced || $profile == q8-packed || $profile == q4 || $profile == history || $profile == code ]]; then
        export INKLING_LIVE_CKPT=${INKLING_LIVE_CKPT:-1} INKLING_TOOL_ATTN=${INKLING_TOOL_ATTN:-1}
        export INKLING_DEVICE_SAMPLE=${INKLING_DEVICE_SAMPLE:-1}
        if (( DRAFT > 0 )); then
            export INKLING_LAZY_DRAFT=${INKLING_LAZY_DRAFT:-1} INKLING_DRAFT_GRAPH=${INKLING_DRAFT_GRAPH:-1}
            export XOLOTL_DSPARK_WINDOW=${XOLOTL_DSPARK_WINDOW:-4096} XOLOTL_DSPARK_TAU=${XOLOTL_DSPARK_TAU:-0.45}
        fi
    fi
fi
# Several upstream flags use getenv() presence. An explicit zero should turn them off.
for option in INKLING_FAR_FA INKLING_SAGE INKLING_COMPACT_MMQ INKLING_PROMPT_CTRL INKLING_TOOL_ATTN \
              INKLING_LIVE_CKPT INKLING_DEVICE_SAMPLE INKLING_DEVICE_VERIFY INKLING_LOOKUP_DRAFT \
              INKLING_LOOKUP_MULTIPLE INKLING_LAZY_DRAFT INKLING_DRAFT_GRAPH INKLING_DRAFT_Q8 \
              INKLING_SITU_MMQ INKLING_SAGE_DIRECT INKLING_PACK_PROJ INKLING_STEADY_DRAFT INKLING_BATCH_VERIFY; do
    if [[ ${!option:-} == 0 ]]; then unset "$option"; fi
done
if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Start the local OpenAI-compatible Inkling 2 Mini server with ./run.sh.

PROFILE=agent     262,144 tokens, full Q8 and eight-token history drafting
PROFILE=pi        Default. Full Q8 with on-demand GPU cache and history-based speculative decoding
PROFILE=code      262,144 tokens, Q8 keys and Q4 values, five-token DSpark for cached code
PROFILE=q8        262,144 tokens, full Q8 plus the compact five-token DSpark drafter
PROFILE=q8-seeded 262,144 tokens, full Q8 and target-seeded DSpark for sustained cached coding
PROFILE=q8-balanced 262,144 tokens, full Q8, staged sliding attention and target-seeded DSpark for Pi
PROFILE=q8-packed 262,144 tokens, same neural profile with a losslessly packed BF16 output head
PROFILE=history   262,144 tokens, full Q8 and five-token history drafting
PROFILE=q4        262,144 tokens, rotated Q4 and four-token DSpark
PROFILE=long      524,288 tokens (rotated Q4)
PROFILE=max       1,048,576 tokens (rotated Q4 with expert offload)
PROFILE=native or native-long selects the NInfer comparison backend.
PROFILE=batched   Four NInfer decode lanes, 262,144 shared KV tokens, dynamic vision.
                  Requires ./setup.sh native. MAX_CONCURRENCY overrides its lane count.

Pi and agent accept images by default. VISION=gpu, cpu or off selects Xolotl's
image encoder. INKLING_MMPROJ overrides the F16 projector installed by setup.sh.
HOST, PORT, CTX, KV, CHUNK and DRAFT override the profile. DRAFT controls DSpark.
INKLING_BRANCH_MIB=0 disables the approximately 4.3 GiB host cache for returning to earlier Pi histories.
TUNING=manual leaves kernel switches and history drafting to the caller. See PROGRESS.md.
HELP
    exit 0
fi
host=${HOST:-127.0.0.1}
port=${PORT:-18422}
mkdir -p logs
# Check the port before loading several GiB of weights into an already-busy GPU.
python3 - "$host" "$port" <<'PYPORT'
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
try:
    entries = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    family, kind, proto, _, address = entries[0]
    with socket.socket(family, kind, proto) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(address)
except OSError as error:
    sys.exit(f"Cannot bind {host}:{port}: {error}")
PYPORT
# Stock Pi reads custom providers from models.json. Refresh the local entry as
# this server becomes ready. Isolated benchmark ports keep their own Pi state.
register_pi=${INKLING_REGISTER_PI:-auto}
if [[ $register_pi == 1 || ($register_pi == auto && $port == 18422 && $host == 127.0.0.1) ]]; then
    client_host=$host
    case "$host" in 0.0.0.0) client_host=127.0.0.1 ;; ::) client_host='[::1]' ;; *:*) client_host="[$host]" ;; esac
    INKLING_URL="http://$client_host:$port/v1" python3 "$root/pi_config.py" --wait-for-server "$$" &
fi
history=0
if [[ $engine == xolotl ]]; then history=${INKLING_LOOKUP_DRAFT:-0}; fi
printf 'Inkling 2 Mini | %s | context %s | KV %s | chunk %s | DSpark %s | history draft %s\n' "$engine" "$CTX" "$KV" "$CHUNK" "$DRAFT" "$history" >&2
if [[ $engine == native ]]; then
    lanes=1
    native_vision=off
    args=(models/inkling2_mini.ninfer --host "$host" --port "$port" --max-context "$CTX" --kv-capacity "$CTX" --continuation-cache l1 --continuation-cache-l1-mib 4096 --kv-dtype "$KV" --prefill-chunk "$CHUNK")
    if [[ $profile == batched ]]; then
        lanes=4
        native_vision=dynamic
        args+=(--no-cuda-graph --default-max-tokens "$CTX")
    fi
    args+=(--max-concurrency "${MAX_CONCURRENCY:-$lanes}" --vision "${VISION:-$native_vision}")
    if [[ ${COLD_BENCH:-0} == 1 ]]; then args+=(--no-prefix-reuse --continuation-cache off); fi
    if [[ -n ${REQUEST_LOG:-} ]]; then args+=(--request-log-jsonl "$REQUEST_LOG"); fi
    if (( DRAFT > 0 )); then args+=(--spec dspark --draft-tokens "$DRAFT"); fi
    exec build-native/apps/ninfer-serve "${args[@]}" "$@"
elif [[ $engine == xolotl ]]; then
    image_default=off
    if [[ $profile == pi || $profile == agent ]]; then image_default=gpu; fi
    export VISION=${VISION:-$image_default}
    case $VISION in gpu|cpu|off) ;; *) echo "Xolotl VISION must be gpu, cpu or off" >&2; exit 2;; esac
    if [[ $VISION != off ]]; then
        export INKLING_MMPROJ=${INKLING_MMPROJ:-"$root/models/mmproj-F16.gguf"}
        [[ -r $INKLING_MMPROJ ]] || { echo "Missing image projector: $INKLING_MMPROJ. Run ./setup.sh to install it." >&2; exit 1; }
    fi
    export PYTHONPATH="$root/vendor/xolotl"
    cfg=$(mktemp "$root/logs/xolotl.XXXXXXXX.json")
    .venv/bin/python - "$cfg" <<'PY'
import json, os, sys
from pathlib import Path
root = Path.cwd()
get = os.environ.get
args = ["--no-park-copy", "--native", str(Path(os.environ.get("INKLING_GGUF", root / "models/Inkling-2-Mini-NVFP4-XL.gguf")).resolve()), "--context", os.environ["CTX"], "--ubatch",os.environ["CHUNK"], "--kv-type", os.environ["KV"]]
if int(get("DRAFT",0)):
    args.extend(["--dspark",str(Path(get("INKLING_DRAFTER",root / "models/dspark/dspark-Inkling-2-Mini-BF16.gguf")).resolve())])
if get("VRAM_BUDGET"):
    args.extend(["--vram-budget-mib", get("VRAM_BUDGET")])
cfg = dict(arch="inkling2_loop", exe=str(Path(os.environ.get("INKLING_EXE",root/"build-serving/xolotl-inkling")).resolve()), cwd=str(root), args=args, tokenizer=str(root/"models/tokenizer"), model_name="inkling-2-mini", log=str(Path(get("INKLING_ENGINE_LOG",root/"logs/xolotl-engine.log")).resolve()))
if get("VISION") != "off":
    args.extend(["--mmproj", str(Path(os.environ["INKLING_MMPROJ"]).resolve()), "--vision-device", os.environ["VISION"]])
    cfg.update(vision={"in_engine": True, "max_tokens": 4096},
               image_pad="<|unused_200054|>", vision_start="<|content_image|>")
if get("REQUEST_LOG"):
    cfg["request_log"] = str(Path(os.environ["REQUEST_LOG"]).resolve())
Path(sys.argv[1]).write_text(json.dumps(cfg))
PY
    export XOLOTL_DSPARK_MAXD=${DRAFT:-3}
    exec .venv/bin/python -m serve.server --engine strata --config "$cfg" --host "$host" --port "$port" "$@"
else
    echo "Unknown ENGINE=$engine" >&2
    exit 2
fi
