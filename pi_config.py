"""Sync Inkling's served limits and thinking levels to Pi's models.json."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--print", action="store_true", dest="print_config",
                  help="print the stock Pi provider JSON without reading or writing Pi settings")
mode.add_argument("--wait-for-server", type=int, metavar="PID",
                    help="retry discovery while this server process starts")
args = parser.parse_args()
url = os.environ.get("INKLING_URL", "http://127.0.0.1:18422/v1").rstrip("/")
deadline = time.monotonic() + 300
while True:
    if args.wait_for_server:
        try:
            os.kill(args.wait_for_server, 0)
        except ProcessLookupError:
            raise SystemExit(0)
    try:
        with urllib.request.urlopen(url + "/models", timeout=8) as response:
            model = next((m for m in json.load(response)["data"] if m["id"] == "inkling-2-mini"), None)
        if model is not None:
            break
        failure = "inkling-2-mini is not loaded"
    except urllib.error.HTTPError as error:
        if error.code != 503:
            raise
        failure = str(error)
    except (urllib.error.URLError, TimeoutError) as error:
        failure = str(error)
    if not args.wait_for_server or time.monotonic() >= deadline:
        raise SystemExit(f"Could not register Inkling in Pi from {url}/models: {failure}")
    time.sleep(1)
window = model.get("context_window") or model.get("meta", {}).get("n_ctx")
if type(window) is not int or window <= 0:
    raise ValueError("The server did not report a valid context window")
output = model.get("max_output_tokens", window)
if type(output) is not int or not 0 < output <= window:
    raise ValueError("The server did not report a valid output limit")
# Earlier Inkling model cards only reported the context length.
efforts = model.get("supported_reasoning_efforts", ["none", "low", "medium", "high"])
if not isinstance(efforts, list) or not all(isinstance(value, str) for value in efforts):
    raise ValueError("Invalid supported_reasoning_efforts in the model card")
pi_levels = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
level_map = {}
for level in pi_levels:
    wire_value = "none" if level == "off" else level
    level_map[level] = wire_value if wire_value in efforts else None


def update_provider(config):
    providers = config.setdefault("providers", {})
    name = "inkling-4090"
    provider = providers.setdefault(name, {})
    provider.setdefault("api", "openai-completions")
    provider.setdefault("apiKey", "local")
    provider["baseUrl"] = url
    models = provider.setdefault("models", [])
    configured = next((m for m in models if m["id"] == model["id"]), None)
    if configured is None:
        configured = {"id": model["id"], "name": "Inkling 2 Mini (RTX 4090)"}
        models.append(configured)
    image_capable = ("image" in model.get("architecture", {}).get("input_modalities", [])
                     or model.get("modalities", {}).get("vision") is True)
    configured.update(contextWindow=window, maxTokens=output, input=["text", "image"] if image_capable else ["text"],
                      reasoning=any(level_map[level] is not None for level in pi_levels[1:]),
                      thinkingLevelMap=level_map)
    configured.setdefault("compat", {}).update(supportsStore=False, supportsDeveloperRole=False,
                                               supportsReasoningEffort=True, thinkingFormat="openai",
                                               maxTokensField="max_tokens")


if args.print_config:
    config = {}
    update_provider(config)
    print(json.dumps(config, indent=2))
    raise SystemExit(0)

import fcntl

agent = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".pi" / "agent")).expanduser()
agent.mkdir(parents=True, exist_ok=True)
dest = agent/"models.json"
with (agent/".inkling-provider.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    config = json.loads(dest.read_text()) if dest.exists() else {}
    before = json.dumps(config, sort_keys=True)
    update_provider(config)
    if json.dumps(config, sort_keys=True) != before:
        with tempfile.NamedTemporaryFile(mode="w", dir=agent, prefix=".inkling-models-", delete=False) as file:
            json.dump(config, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(file.name, dest)
