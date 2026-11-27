"""Save immutable, complete native input/output tapes from explicit benchmark runs."""
import array
import os
from pathlib import Path
import sys
import tempfile

def store(directory, ids, generated):
    if len(ids)<200_000 or not generated:return
    target=Path(directory)
    target.mkdir(mode=0o700,parents=True,exist_ok=True)
    # The leading inputs' count separates the untouched native prompt and reply.
    values=array.array("I",[len(ids),len(generated)])
    values.extend(ids)
    values.extend(generated)
    if values.itemsize != 4:raise RuntimeError("Token capture requires uint32")
    if sys.byteorder!="little":values.byteswap()
    with tempfile.NamedTemporaryFile(dir=target,prefix=".turn-",delete=False) as f:
        values.tofile(f)
    os.replace(f.name,target/(Path(f.name).name[1:]+".u32"))
