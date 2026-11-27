"""Measure real server readiness with a known GGUF page-cache state, without issuing a Pi request."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.request

from file_residency import resident_bytes

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--exe",required=True,type=Path)
p.add_argument("--mode",required=True,choices=("default","mapped","mapped-pin","read-pin"))
p.add_argument("--cache",required=True,choices=("warm","tail-cold"))
p.add_argument("--label",required=True)
args=p.parse_args()
if not re.fullmatch(r"[a-z0-9-]+",args.label):p.error("invalid label")
root=Path(__file__).resolve().parent.parent
out=root/"logs/round3"/args.label
out.mkdir(exist_ok=True)
weight=root/"models/Inkling-2-Mini-NVFP4-XL.gguf"
with weight.open("rb",buffering=0) as f:
    scratch=bytearray(4<<20)
    while f.readinto(scratch):
        pass
    if args.cache=="tail-cold":
        cold_from=((weight.stat().st_size-(4<<30))//4096)*4096
        os.posix_fadvise(f.fileno(),cold_from,0,os.POSIX_FADV_DONTNEED)
before=resident_bytes(weight)
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
env={**os.environ,"PROFILE":"pi","PORT":str(port),"HOST":"127.0.0.1","INKLING_EXE":str(args.exe.resolve()),
     "INKLING_WEIGHT_IO":args.mode,"INKLING_ENGINE_LOG":str(out/"engine.log"),"PYTHONUNBUFFERED":"1"}
with (out/"server.log").open("w") as log:
    started=time.monotonic()
    server=subprocess.Popen([str(root/"run.sh")],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        while True:
            if server.poll() is not None:raise RuntimeError("engine exited before readiness")
            if time.monotonic()-started>360:raise TimeoutError("server readiness")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models",timeout=.5) as resp:
                    if any(model.get("id")=="inkling-2-mini" for model in json.load(resp)["data"]):break
            except OSError:pass
            time.sleep(.1)
        ready=time.monotonic()-started
        end=resident_bytes(weight)
        line=re.search(r"GGUF weight transfer (\d+) bytes in ([0-9.]+) ms \(([^)]+)\)",(out/"engine.log").read_text())
        if not line or line[3]!=args.mode:raise ValueError("missing native transfer timing")
        summary={"mode":args.mode,"cache":args.cache,"ready_s":ready,"weight_ms":float(line[2]),"weight_bytes":int(line[1]),
                 "before_launch":before,"after_load":end,"recorded":datetime.now(timezone.utc).isoformat()}
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary))
    finally:
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid,signal.SIGKILL)
                server.wait()
