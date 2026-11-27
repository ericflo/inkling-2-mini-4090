"""Measure ordered XXH3 validation on a committed Inkling prefix at known OS residency.

With a saved prefix in logs/round3/stock-prefix-xxh3, build the reader from the repo root:
    c++ -std=c++17 -O3 -pthread tuning/prefix-readahead-bench.cpp -o logs/round3/prefix-readahead-bench
"""
import json
import os
from pathlib import Path
import subprocess
from file_residency import resident_bytes

root=Path(__file__).resolve().parent.parent
out=root/'logs/round3'
files=[p for p in (out/'stock-prefix-xxh3').glob('*.bin') if p.with_suffix('.idx').is_file()]
if len(files)!=1:raise ValueError('expected one committed stock Pi snapshot')
path=files[0]
summary=out/'prefix-readers.json'
rows=[]
for cache in ('warm','cold'):
    for repeat,modes in enumerate(((0,2,4,1),(1,4,2,0))):
        for readers in modes:
            with path.open('rb',buffering=0) as f:
                if cache=='warm':
                    buf=bytearray(4<<20)
                    while f.readinto(buf):pass
                else:
                    os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            before=resident_bytes(path)
            values=subprocess.check_output([str(out/'prefix-readahead-bench'),str(path),str(readers)],text=True).split()
            size,signature,seconds=int(values[0]),values[1],float(values[2])
            if size!=path.stat().st_size or (rows and rows[0]['signature']!=signature):raise ValueError('file changed or reader digest mismatch')
            rows.append(dict(cache=cache,repeat=repeat,readers=readers,bytes=size,signature=signature,seconds=seconds,before=before))
            tmp=summary.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(summary)
            print(cache,repeat,readers,round(100*before['resident_bytes']/size,1),seconds,flush=True)
