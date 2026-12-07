"""Build a supervised corpus that maps a digit (as text) to its MNIST variants as raw pixels.

labels.json (written by fetch_mnist.py) maps each PNG to its digit. For each variant the corpus
has one example whose output is the 784 raw grayscale bytes of the image (.raw, no PNG
container and no compression):

    ### input
    7
    ### output
    [[file:images/digit_7_3.raw]]

All variants of a digit share the same input. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build(mnist: Path, out: Path, per_digit: int = 0) -> int:
    """per_digit=0 keeps every variant; N keeps the first N variants of each digit."""
    labels = json.loads((mnist / "labels.json").read_text())
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    parts = []
    kept: dict[int, int] = {}
    for name, digit in sorted(labels.items(), key=lambda kv: (kv[1], kv[0])):
        if per_digit and kept.get(digit, 0) >= per_digit:
            continue
        kept[digit] = kept.get(digit, 0) + 1
        raw = name[:-4] + ".raw"
        shutil.copyfile(mnist / raw, images / raw)
        parts.append(f"### input\n{digit}\n### output\n[[file:images/{raw}]]\n")
    (out / "corpus.txt").write_text("\n".join(parts), encoding="utf-8")
    return len(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mnist", default=str(Path(__file__).parent / "mnist"))
    p.add_argument("--out", default="run")
    p.add_argument("--per-digit", type=int, default=0,
                   help="variants per digit to use (0 = all)")
    a = p.parse_args()
    count = build(Path(a.mnist), Path(a.out), a.per_digit)
    print(f"wrote {count} examples to {Path(a.out) / 'corpus.txt'}")


if __name__ == "__main__":
    main()
