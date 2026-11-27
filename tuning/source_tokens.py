"""Build the pinned 262,144-token source stream shared by the accuracy and latency tests."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from tokenizers import Tokenizer


def source_token_file(root: Path) -> Path:
    destination = root / "logs/quality-262/ids.csv"
    if destination.exists():
        return destination
    checkout = root / "vendor/ninfer"
    tokenizer = Tokenizer.from_file(str(root / "models/official/tokenizer.json"))
    sections = []
    characters = 0
    for path in sorted((checkout / "src").rglob("*")):
        if path.suffix not in {".cpp", ".h", ".cu", ".cuh"}:
            continue
        section = f"\n--- {path.relative_to(checkout)} ---\n" + path.read_text()
        sections.append(section)
        characters += len(section)
        if characters >= 2_200_000:
            break
    tokens = tokenizer.encode("".join(sections)).ids[:262144]
    if len(tokens) != 262144:
        raise RuntimeError("The pinned source checkout did not fill 262,144 positions")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=destination.parent, delete=False) as tmp:
        tmp.write(",".join(map(str, tokens)))
    Path(tmp.name).replace(destination)
    return destination


def review_token_file(root: Path) -> Path:
    """Eight 512-token excerpts of held-out tests, scripts and product documentation."""
    destination = root / "logs/quality-review/ids.csv"
    if destination.exists():
        return destination
    paths = (
        "docs/continuation-cache.md",
        "scripts/prefill_probe.py",
        "tests/test_inkling_tool_call_parser.cpp",
        "docs/serving.md",
        "tests/test_continuation_candidate_selection.cpp",
        "scripts/decision_probe.py",
        "docs/turn-checkpoint-ring.md",
        "tests/test_response_store.cpp",
    )
    tokenizer = Tokenizer.from_file(str(root / "models/official/tokenizer.json"))
    prefix = list(map(int, source_token_file(root).read_text().split(",")))[:258048]
    for name in paths:
        source = (root / "vendor/ninfer" / name).read_text()
        tokens = tokenizer.encode(source).ids
        header = tokenizer.encode("\n--- " + name + " ---\n").ids
        length = 512 - len(header)
        if len(tokens) < length:
            raise ValueError(f"short review fixture {name}")
        start = (len(tokens) - length) // 3
        prefix.extend(header)
        prefix.extend(tokens[start : start + length])
    assert len(prefix) == 262144
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=destination.parent, delete=False) as tmp:
        tmp.write(",".join(map(str, prefix)))
    Path(tmp.name).replace(destination)
    return destination
