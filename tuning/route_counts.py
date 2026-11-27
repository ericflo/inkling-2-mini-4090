#!/usr/bin/env python3
"""Convert Xolotl's route trace to visits per physical layer and expert."""

import argparse
import struct
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("trace", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
counts = np.zeros((24, 128), dtype=np.int64)
with a.trace.open("rb") as f:
    if struct.unpack("<III", f.read(12)) != (0x54525851, 1, 0):
        raise SystemExit("unrecognized trace header")
    while hdr := f.read(32):
        slot, layer, visit, t, k, reserved, pos = struct.unpack("<6iq", hdr)
        ids = np.frombuffer(f.read(4 * t * k), dtype="<i4")
        f.seek(4 * t * k, 1)
        counts[layer] += np.bincount(ids, minlength=128)
np.savetxt(a.output, counts, fmt="%d")
