"""Exercise Inkling's image API with pixel-only labels and optional long source context."""
import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def screenshot(label, size):
    image = Image.new("RGB", size, "#f5f6fa")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", min(size) // 7)
    draw.text((size[0] // 2, size[1] // 2), label, font=font, anchor="mm", fill="#18243a")
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def image_part(data):
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def text_part(s):
    return {"type": "text", "text": s}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18422/v1")
    parser.add_argument("--source-tokens", type=int, default=0)
    parser.add_argument("--size", nargs=2, type=int, default=(640, 480))
    parser.add_argument("--first-only", action="store_true", help="measure one fresh image and source request")
    parser.add_argument("--check-reuse", action="store_true", help="also verify cache isolation and follow-up hits")
    args = parser.parse_args()
    source = []
    if args.source_tokens:
        from source_tokens import source_token_file
        from tokenizers import Tokenizer
        ids = list(map(int, source_token_file(ROOT).read_text().split(",")))
        tok = Tokenizer.from_file(str(ROOT / "models/official/tokenizer.json"))
        source = [text_part("Source excerpt for reference:\n" + tok.decode(ids[:args.source_tokens]))]

    def ask(name, messages, expected):
        payload = {"model": "inkling-2-mini", "messages": messages}
        req = urllib.request.Request(args.url + "/chat/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as response:
            body = json.load(response)
        message = body["choices"][0]["message"]
        answer = message.get("content") or ""
        print(json.dumps(dict(case=name, seconds=round(time.monotonic()-start, 3),
                              answer=answer, usage=body["usage"])), flush=True)
        if expected not in answer:
            raise RuntimeError(f"{name}: expected {expected!r} in final answer")
        return messages + [message], body["usage"]

    a, b = (image_part(screenshot(label, tuple(args.size))) for label in ("LIME 731", "MINT 284"))
    question = text_part("Read the label on the last image. Give its word and number.")
    def request(part):
        return [{"role": "user", "content": [part, *source, question]}]
    original, first = ask("first", request(a), "LIME 731")
    if args.first_only:
        return
    _, followup = ask("followup", original + [{"role": "user", "content": "Repeat the label you saw."}], "LIME 731")
    changed, replacement = ask("replacement", request(b), "MINT 284")
    if args.check_reuse:
        if followup["prompt_tokens_details"]["cached_tokens"] < first["prompt_tokens"] - 1:
            raise RuntimeError("The unchanged image history was reread")
        if replacement["prompt_tokens_details"]["cached_tokens"] > 32:
            raise RuntimeError("The cache reused positions beyond the changed first image")
    ask("two-images", changed + [{"role": "user", "content": [a, question]}], "LIME 731")


if __name__ == "__main__":
    main()
