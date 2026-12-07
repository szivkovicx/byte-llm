"""Build a supervised corpus that maps an MNIST image (raw pixels) to its digit as text.

Only the first `--per-digit` variants of each digit are used for training. The rest stay in
mnist/ as a held-out set for evaluate.py.

    ### input
    [[file:images/digit_7_0.raw]]
    ### output
    7

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def build(mnist: Path, out: Path, per_digit: int) -> int:
    labels = json.loads((mnist / "labels.json").read_text())
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    parts, kept = [], {}
    for name, digit in sorted(labels.items(), key=lambda kv: (kv[1], kv[0])):
        if kept.get(digit, 0) >= per_digit:
            continue
        kept[digit] = kept.get(digit, 0) + 1
        raw = name[:-4] + ".raw"
        shutil.copyfile(mnist / raw, images / raw)
        parts.append(f"### input\n[[file:images/{raw}]]\n### output\n{digit}\n")
    (out / "corpus.txt").write_text("\n".join(parts), encoding="utf-8")
    return len(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mnist", default=str(Path(__file__).parent / "mnist"))
    p.add_argument("--out", default="run")
    p.add_argument("--per-digit", type=int, default=10)
    a = p.parse_args()
    count = build(Path(a.mnist), Path(a.out), a.per_digit)
    print(f"wrote {count} examples to {Path(a.out) / 'corpus.txt'}")


if __name__ == "__main__":
    main()
