"""Register the local endpoint in Pi's standard models.json without setting generation options."""
import fcntl
import json
import os
from pathlib import Path
import tempfile
import urllib.request

url = os.environ.get("INKLING_URL", "http://127.0.0.1:18422/v1").rstrip("/")
with urllib.request.urlopen(url + "/models", timeout=8) as response:
    model = next(entry for entry in json.load(response)["data"] if entry["id"] == "inkling-2-mini")
window = model.get("context_window") or model.get("meta", {}).get("n_ctx")
if type(window) is not int or window <= 0:
    raise ValueError("The server did not report a valid context window")
agent = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".pi" / "agent")).expanduser()
agent.mkdir(parents=True, exist_ok=True)
dest = agent/"models.json"
with (agent/".inkling-provider.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    config = json.loads(dest.read_text()) if dest.exists() else {}
    providers = config.setdefault("providers", {})
    name = "inkling-4090"
    before = json.dumps(config, sort_keys=True)
    provider = providers.setdefault(name, {"baseUrl": url, "api": "openai-completions", "apiKey": "local", "models": []})
    provider["baseUrl"] = url
    models = provider.setdefault("models", [])
    configured = next((m for m in models if m["id"] == model["id"]), None)
    if configured is None:
        configured = {"id": model["id"], "name": "Inkling 2 Mini (RTX 4090)", "reasoning": True,
                      "input": ["text"], "compat": {"supportsStore": False, "supportsDeveloperRole": False,
                      "supportsReasoningEffort": True, "thinkingFormat": "openai", "maxTokensField": "max_tokens"}}
        models.append(configured)
    configured["contextWindow"] = window
    if json.dumps(config, sort_keys=True) != before:
        with tempfile.NamedTemporaryFile(mode="w", dir=agent, prefix=".inkling-models-", delete=False) as file:
            json.dump(config, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(file.name, dest)
