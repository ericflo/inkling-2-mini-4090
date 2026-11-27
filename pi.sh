#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -x "$root/.tools/pi/node_modules/.bin/pi" ]]; then
    pi_cmd="$root/.tools/pi/node_modules/.bin/pi"
else
    pi_cmd=pi
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'pi.sh runs Pi in the current checkout, using the local Inkling server.'
    echo 'Start run.sh first. INKLING_URL selects the local endpoint. All Pi CLI arguments pass through.'
    exec "$pi_cmd" --help
fi
# An isolated Pi state can reuse the installed read-only search tools offline.
if [[ -d "$HOME/.pi/agent/bin" ]]; then
    export PATH="$PATH:$HOME/.pi/agent/bin"
fi
export INKLING_URL=${INKLING_URL:-http://127.0.0.1:${PORT:-18422}/v1}
python3 "$root/pi_config.py"
exec "$pi_cmd" --model inkling-4090/inkling-2-mini "$@"
