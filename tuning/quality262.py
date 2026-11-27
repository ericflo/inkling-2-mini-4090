#!/usr/bin/env python3
"""Score the final 2,048 real source tokens of a fully occupied 262,144-token window."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from source_tokens import review_token_file, source_token_file

root = Path(__file__).resolve().parent.parent
os.chdir(root)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "variant",
    choices=[
        "f16",
        "q8-ref",
        "q8-sage",
        "k8v4-sage",
        "k4v8-sage",
        "k4v4-sage",
        "q8-flash",
        "full-q4-sage",
        "full-f16",
        "q8-experts-sage",
        "restored-sage",
    ],
)
p.add_argument("--corpus", choices=["kernel", "review"], default="kernel")
p.add_argument("--label", help="save a separate score for a runtime configuration")
p.add_argument("--ubatch", type=int, default=2048, help="prompt rows per native forward")
p.add_argument("--score-tokens", type=int, help="length of the scored suffix")
p.add_argument("--decode-batch", choices=range(1, 9), type=int, help="score the suffix with the decode kernels")
a = p.parse_args()
if not 1 <= a.ubatch <= 8192:
    p.error("ubatch must be between 1 and 8,192 rows")
if a.label and not a.label.replace("-", "").replace("_", "").isalnum():
    p.error("label must contain letters, numbers, dashes or underscores")
score_tokens = a.score_tokens or (4096 if a.corpus == "review" else 2048)
if not 1 <= score_tokens < 262144:
    p.error("score-tokens must be between one and 262,143")
cache = {
    "f16": "f16",
    "q8-ref": "q8_0",
    "q8-sage": "q8_0",
    "q8-flash": "q8_0",
    "k8v4-sage": "k8v4",
    "k4v8-sage": "k4v8",
    "k4v4-sage": "k4v4",
    "full-q4-sage": "k4v4",
    "full-f16": "f16",
    "q8-experts-sage": "k4v4",
    "restored-sage": "k4v4",
}[a.variant]
w = Path("logs/quality-review" if a.corpus == "review" else "logs/quality-262")
dest = w / (a.label or a.variant)
dest.mkdir(parents=True, exist_ok=True)
ids_path = review_token_file(root) if a.corpus == "review" else source_token_file(root)
env = dict(
    os.environ,
    XOLOTL_INKLING_DUMP_NLL="1",
    XOLOTL_INKLING_DUMP_T="2048",
    XOLOTL_INKLING_DUMP_TAIL=str(score_tokens + 1),
)
if a.decode_batch:
    env["INKLING_SCORE_BATCH"] = str(a.decode_batch)
for key in [
    "INKLING_FAR_FA",
    "INKLING_SAGE",
    "INKLING_PROMPT_CTRL",
    "INKLING_COMPACT_MMQ",
    "INKLING_MMQ_J",
]:
    env.pop(key, None)
if a.variant.endswith(("sage", "flash")):
    env.update(
        INKLING_FAR_FA="1",
        INKLING_FA_TILE="64",
        INKLING_FA_STRIPE="16384",
        INKLING_PROMPT_CTRL="1",
        INKLING_COMPACT_MMQ="1",
        INKLING_MMQ_J="64",
    )
if a.variant.endswith("sage"):
    env["INKLING_SAGE"] = "1"
model = (
    "Inkling-2-Mini-NVFP4" + ("" if a.variant.startswith("full") else "-XL") + ".gguf"
)
if a.variant in {"q8-experts-sage", "restored-sage"}:
    model = "Inkling-2-Mini-" + a.variant.removesuffix("-sage") + ".gguf"
cmd = [
    os.environ.get("INKLING_EXE", "build-xolotl/xolotl-inkling"),
    "--no-park-copy",
    "--dump",
    str(Path("models") / model),
    "--context",
    "262144",
    "--ubatch",
    str(a.ubatch),
    "--kv-type",
    cache,
    "--ids",
    "@" + str(ids_path),
    "--out-dir",
    str(dest),
]
if a.variant == "f16" or a.variant.startswith("full"):
    cmd += ["--vram-budget-mib", "20400"]
    env["INKLING_HOT_LOOPS"] = "1"
with (dest / "engine.log").open("w") as f:
    subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
nll = np.fromfile(dest / "nll.f32", "f4")
choice = np.fromfile(dest / "greedy.i32", "i4")
if (
    nll.size != score_tokens
    or choice.size != score_tokens
    or not np.isfinite(nll).all()
):
    raise ValueError("incomplete score")
row = {
    "variant": a.variant,
    "tokens": score_tokens,
    "first_context": 262144 - score_tokens,
    "corpus": a.corpus,
    "perplexity": float(np.exp(nll.astype("f8").mean())),
}
base = w / "f16" / "greedy.i32"
if base.is_file():
    reference = np.fromfile(base, "i4")
    if reference.size >= score_tokens:
        row["top1_agreement"] = float((choice == reference[-score_tokens:]).mean())
(dest / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
print(json.dumps(row), flush=True)
