#!/usr/bin/env python3
"""Compare cache precision using identical teacher-forced targets and NVFP4-XL weights."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
os.chdir(root)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--long",
    action="store_true",
    help="score 2,048 real source predictions starting at 131,072 tokens",
)
args = parser.parse_args()
tok = Tokenizer.from_file("models/official/tokenizer.json")
work = Path("logs/quality-long" if args.long else "logs/quality")
work.mkdir(exist_ok=True, parents=True)
if args.long:
    source = []
    n_chars = 0
    for path in sorted(Path("vendor/ninfer/src").rglob("*")):
        if path.suffix not in {".cpp", ".h", ".cu", ".cuh"}:
            continue
        section = f"\n--- {path.relative_to('vendor/ninfer')} ---\n" + path.read_text()
        source.append(section)
        n_chars += len(section)
        if n_chars >= 900_000:
            break
    ids = tok.encode("".join(source)).ids[:133120]
    if len(ids) != 133120:
        raise ValueError("insufficient source for the long context test")
    formats = [("f16", "f16"), ("q8", "q8_0"), ("k4v4", "k4v4")]
    expected, chunk, context = 2048, 1024, len(ids)
else:
    source = Path("vendor/ninfer/docs/maintainer/inkling-2-mini-model.md").read_text()
    ids = tok.encode(source).ids[:4096]
    formats = [
        ("f16", "f16"),
        ("f16-repeat", "f16"),
        ("q8", "q8_0"),
        ("k8v4", "k8v4"),
        ("k4v4", "k4v4"),
    ]
    expected, chunk, context = len(ids) - 1, 128, 8192

ids_file = work / "ids.csv"
ids_file.write_text(",".join(map(str, ids)))
env = dict(os.environ, XOLOTL_INKLING_DUMP_NLL="1", XOLOTL_INKLING_DUMP_T=str(chunk))
if args.long:
    env["XOLOTL_INKLING_DUMP_TAIL"] = str(expected + 1)
baseline = None
for name, cache in formats:
    dest = work / name
    dest.mkdir(exist_ok=True)
    cmd = [
        "build-xolotl/xolotl-inkling",
        "--no-park-copy",
        "--dump",
        "models/Inkling-2-Mini-NVFP4-XL.gguf",
        "--context",
        str(context),
        "--ubatch",
        str(chunk),
        "--kv-type",
        cache,
        "--ids",
        "@" + str(ids_file),
        "--out-dir",
        str(dest),
    ]
    with (dest / "engine.log").open("w") as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    nll = np.fromfile(dest / "nll.f32", dtype=np.float32).astype(float)
    if len(nll) != expected or not np.all(np.isfinite(nll)):
        raise ValueError(f"{name}: invalid teacher-forced scores")
    if baseline is None:
        baseline = nll
    row = {
        "cache": name,
        "tokens": len(nll),
        "first_context": len(ids) - expected,
        "mean_nll": nll.mean(),
        "ppl": np.exp(nll.mean()),
        "delta_nll": (nll - baseline).mean(),
        "mean_abs_delta": np.abs(nll - baseline).mean(),
    }
    if args.long:
        greedy = np.fromfile(dest / "greedy.i32", dtype=np.int32)
        if len(greedy) != expected:
            raise ValueError(f"{name}: missing greedy predictions")
        if name == "f16":
            reference_ids = greedy
        row["top1_agreement"] = float(np.mean(greedy == reference_ids))
    print(json.dumps(row), flush=True)
