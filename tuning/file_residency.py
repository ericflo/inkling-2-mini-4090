"""Count file pages already resident in Linux RAM without reading their contents."""
import ctypes
import mmap
from pathlib import Path

_libc = ctypes.CDLL(None, use_errno=True)

def resident_bytes(path):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            size = len(mapping)
            pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vector = (ctypes.c_ubyte * pages)()
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            status = _libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vector)
            if status != 0:
                return None
            present = bytes(vector).translate(bytes(i & 1 for i in range(256))).count(1)
            return {"file_bytes": size, "resident_bytes": min(size, present * mmap.PAGESIZE)}
    except (OSError, ValueError):
        return None

def snapshot(model, catalogue=None):
    counts = {"weights": resident_bytes(model)}
    if catalogue:
        counts["saved_prefixes"] = [resident_bytes(path) for path in sorted(Path(catalogue).glob("*.bin"))]
    return counts
