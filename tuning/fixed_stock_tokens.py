"""Compare target forward time and predictions on a stock Pi turn's complete token sequence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("tapes", type=Path)
p.add_argument("--label",required=True)
p.add_argument("--batch",type=int,choices=(1,2,4,8),default=8)
p.add_argument("--exe",type=Path,required=True)
p.add_argument("--gguf",type=Path,default=root/"models/Inkling-2-Mini-NVFP4-XL.gguf")
p.add_argument("--ubatch",type=int,default=2048)
p.add_argument("--kv-type",choices=("q8_0","f16"),default="q8_0")
p.add_argument("--vram-budget",type=int)
args=p.parse_args()
out=root/"logs/round3"/args.label
out.mkdir(exist_ok=True)
# Choose the longest complete reply, breaking ties with its content hash. The
# manifest freezes this choice across configurations even if more tapes arrive.
manifest=args.tapes/"fixed-input.json"
if not manifest.exists():
    candidates=[]
    for f in args.tapes.rglob("*.u32"):
        meta=np.fromfile(f,"<u4",count=2)
        if len(meta)!=2:continue
        n,m=map(int,meta)
        if n<200000 or n+m>262144 or m<8 or f.stat().st_size!=(n+m+2)*4:continue
        candidates.append((m,hashlib.sha256(f.read_bytes()).hexdigest(),str(f.relative_to(args.tapes))))
    if not candidates:raise ValueError("No complete stock Pi reply in this tape directory")
    m,sha,name=max(candidates)
    manifest.write_text(json.dumps({"file":name,"sha256":sha},indent=2)+"\n")
record=json.loads(manifest.read_text())
raw=(args.tapes/record["file"]).read_bytes()
if hashlib.sha256(raw).hexdigest()!=record["sha256"]:raise ValueError("Tape hash mismatch")
data=np.frombuffer(raw,"<u4")
n,m=map(int,data[:2])
if len(data)!=n+m+2:raise ValueError("Incomplete stock Pi tape")
ids=out/"input.ids"
with ids.open("w") as fd:
    fd.write(",".join(str(int(t)) for t in data[2:]))
env={**os.environ,"INKLING_TIME_FIXED_TOKENS":"1","INKLING_SCORE_BATCH":str(args.batch),
     "XOLOTL_INKLING_DUMP_NLL":"1","XOLOTL_INKLING_DUMP_T":"2048","XOLOTL_INKLING_DUMP_TAIL":str(m+1),
     "INKLING_SAGE":"1","INKLING_FAR_FA":"1","INKLING_FA_TILE":"64","INKLING_FA_STRIPE":"16384",
     "INKLING_SAGE_PAIRS":"1","INKLING_SAGE_GEOMETRY":"1","INKLING_COMPACT_MMQ":"1","INKLING_MMQ_J":"64"}
if not 1<=args.ubatch<=8192 or not args.gguf.is_file():p.error("invalid prefill batch or missing model")
budget=["--vram-budget-mib",str(args.vram_budget)] if args.vram_budget else []
with (out/"engine.log").open("w") as log:
    subprocess.run([str(args.exe.resolve()),"--no-park-copy","--dump",str(args.gguf.resolve()),*budget,
        "--context","262144","--ubatch",str(args.ubatch),"--kv-type",args.kv_type,"--ids","@"+str(ids),"--out-dir",str(out)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
text=(out/"engine.log").read_text()
timing=re.search(r"Fixed completion: (\d+) positions, ([0-9.]+) ms target-forward",text)
if not timing or int(timing[1])!=m+1:raise ValueError("Missing fixed-work timing")
scores=np.fromfile(out/"nll.f32","<f4");pred=np.fromfile(out/"greedy.i32","<i4")
if len(scores)!=m or len(pred)!=m or not np.isfinite(scores).all():raise ValueError("Incomplete model scores")
summary={"gguf":args.gguf.name,"kv_type":args.kv_type,"ubatch":args.ubatch,"tape_sha256":record["sha256"],"prompt_tokens":n,"reply_tokens":m,"positions":m+1,"batch":args.batch,
         "target_forward_ms":float(timing[2]),"perplexity":float(np.exp(scores.astype("f8").mean())),
         "predictions_sha256":hashlib.sha256(pred.tobytes()).hexdigest()}
prefill=re.search(r"Fixed prefill: (\d+) positions, ([0-9.]+) ms target-forward",text)
if prefill:
    assert int(prefill[1])==n-1
    summary["prefill_positions"]=int(prefill[1])
    summary["prefill_forward_ms"]=float(prefill[2])
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary),flush=True)
