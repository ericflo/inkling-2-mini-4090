"""Build a coding vocabulary for the proposal model from one pinned source tree."""
import argparse
from array import array
from collections import Counter
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rows", type=int, required=True)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
if not 512 <= args.rows <= 200058:
    parser.error("rows must be between 512 and 200058")
tok = Tokenizer.from_file(str(root / "models/official/tokenizer.json"))
tree = root / "vendor/xolotl"
files = subprocess.check_output(["git", "-C", tree, "archive", "HEAD", "src", "README.md"])
counts = Counter()
with tarfile.open(fileobj=BytesIO(files)) as tar:
    for member in sorted(tar.getmembers(), key=lambda f: f.name):
        if member.isfile() and Path(member.name).suffix in {".c", ".cpp", ".cu", ".h", ".md"}:
            text = tar.extractfile(member).read().decode("utf-8", errors="replace")
            counts.update(tok.encode(text, add_special_tokens=False).ids)
reserved = set(range(200000, 200058))
rows = reserved | set(range(args.rows // 2))
for token in sorted(counts, key=lambda i: (-counts[i], i)):
    if len(rows) >= args.rows:
        break
    if 0 <= token < 200058:
        rows.add(token)
for token in range(200058):
    if len(rows) >= args.rows:
        break
    rows.add(token)
with args.output.open("wb") as f:
    array("i", sorted(rows)).tofile(f)
print(f"{len(rows):,} proposal IDs from {sum(counts.values()):,} source tokens")
