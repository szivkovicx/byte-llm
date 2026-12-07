"""Download one MNIST digit image per label (0-9) as a PNG.

Uses the Hugging Face datasets-server API (dataset `ylecun/mnist`, test split). The server
returns JPEG URLs, which are converted to 28x28 grayscale PNG files with Pillow:

    python fetch_mnist.py --out mnist --per-label 20

Output: <out>/digit_<d>_<k>.png for digit d in 0..9 and variant k in 0..per_label-1, plus
<out>/labels.json mapping each file to its digit. Each digit has per_label variants.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

API = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "byte-llm-example/0.1 (educational example)"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def find_rows(per_label: int, scan: int) -> dict[int, list[str]]:
    """Scan the test split and collect image URLs per label (first `per_label` of each)."""
    found: dict[int, list[str]] = {d: [] for d in range(10)}
    offset = 0
    while offset < scan and min(len(v) for v in found.values()) < per_label:
        q = urllib.parse.urlencode({
            "dataset": "ylecun/mnist", "config": "mnist", "split": "test",
            "offset": offset, "length": 100,
        })
        data = json.loads(_get(f"{API}?{q}"))
        for row in data["rows"]:
            label = int(row["row"]["label"])
            if len(found[label]) < per_label:
                found[label].append(row["row"]["image"]["src"])
        offset += 100
        time.sleep(0.2)
    return found


def to_raw(jpeg: bytes) -> bytes:
    """784 raw grayscale bytes, row-major, 0 = background. This is what the model learns."""
    img = Image.open(io.BytesIO(jpeg)).convert("L")
    assert img.size == (28, 28), img.size
    return img.tobytes()


def to_png(jpeg: bytes) -> bytes:
    img = Image.open(io.BytesIO(jpeg)).convert("L")  # 28x28 grayscale
    buf = io.BytesIO()
    # compress_level=0 writes zlib "stored" blocks: the pixel bytes are kept as-is, so every
    # image has the same size and the same chunk layout (the pixel data is not compressed).
    img.save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="mnist")
    p.add_argument("--per-label", type=int, default=20,
                   help="variants per digit: the first 10 train, the rest are held out")
    p.add_argument("--scan", type=int, default=5000,
                   help="how many test rows to look through at most")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found = find_rows(a.per_label, a.scan)
    labels = {}
    for digit in range(10):
        if len(found[digit]) < a.per_label:
            raise SystemExit(f"only {len(found[digit])} images of digit {digit} within "
                             f"{a.scan} rows; raise --scan")
        for k, url in enumerate(found[digit]):
            jpeg = _get(url)
            name = f"digit_{digit}_{k}.png"
            (out / name).write_bytes(to_png(jpeg))
            (out / f"digit_{digit}_{k}.raw").write_bytes(to_raw(jpeg))
            labels[name] = digit
        print(f"digit {digit}: {len(found[digit])} images")
    (out / "labels.json").write_text(json.dumps(labels, indent=2))


if __name__ == "__main__":
    main()
