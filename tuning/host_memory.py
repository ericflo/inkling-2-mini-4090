"""Sample the HTTP server and its dedicated engine while a long-context trial runs."""
import json
from pathlib import Path
import threading

import psutil

def watch(server_pid, destination):
    stop = threading.Event()
    keys = ("VmRSS", "RssAnon", "VmLck", "VmPin")
    maximum = {key:0 for key in keys}
    samples = 0
    def sample():
        nonlocal samples
        server = psutil.Process(server_pid)
        while not stop.is_set():
            totals = {key:0 for key in keys}
            try:
                processes = [server, *server.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            for proc in processes:
                try:
                    data = Path(f"/proc/{proc.pid}/status").read_text()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                for line in data.splitlines():
                    key, _, val = line.partition(":")
                    if key in totals:
                        totals[key] += int(val.split()[0])
            for key,val in totals.items():
                maximum[key] = max(maximum[key],val)
            samples += 1
            stop.wait(0.5)
    worker = threading.Thread(target=sample,daemon=True)
    worker.start()
    def finish():
        stop.set()
        worker.join(timeout=5)
        destination.write_text(json.dumps({"sample_interval_s":0.5,"samples":samples,"peak_kib":maximum},indent=2)+"\n")
    return finish
