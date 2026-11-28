"""Measure simultaneous active slots and aggregate throughput of a local Inkling server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18422")
    parser.add_argument("--clients", type=int, default=4)
    args = parser.parse_args()
    if args.clients < 1:
        parser.error("--clients must be positive")
    url = args.url.rstrip("/")
    ready = threading.Barrier(args.clients + 1)

    def generate(i):
        text = f"Describe the difference between a stack and a queue and give an example using {i+3} plates."
        payload = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": text}]}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        ready.wait()
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as response:
            result = json.load(response)
        if not result["choices"][0]["message"]["content"]:
            raise RuntimeError(f"Client {i} received an empty answer")
        return {"client": i, "seconds": time.monotonic() - start,
                "output_tokens": result["usage"]["completion_tokens"]}

    with ThreadPoolExecutor(args.clients) as clients:
        jobs = [clients.submit(generate, i) for i in range(args.clients)]
        active = 0
        ready.wait()
        while not all(job.done() for job in jobs):
            with urllib.request.urlopen(url + "/slots", timeout=10) as response:
                active = max(active, sum(slot["is_processing"] for slot in json.load(response)))
            time.sleep(0.1)
        results = [job.result() for job in jobs]

    duration = max(r["seconds"] for r in results)
    tokens = sum(r["output_tokens"] for r in results)
    print(json.dumps({"requests": results, "peak_active_slots": active,
                      "aggregate_output_tokens_per_second": round(tokens / duration, 1)}, indent=2))


if __name__ == "__main__":
    main()
