"""Compare generated pixels with the MNIST variants of the requested digit.

Generated files are named generated/<digit>_<sample>.raw (784 grayscale bytes). For each, this
reports the closest variant of that digit by mean absolute pixel error, and the mean error of the
generated image against all variants of the digit. Images are also saved as PNG next to the raw
files so you can look at them. This is a report, not a test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def mae(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mnist", default=str(Path(__file__).parent / "mnist"))
    p.add_argument("--generated", required=True)
    a = p.parse_args()
    labels = json.loads((Path(a.mnist) / "labels.json").read_text())
    variants: dict[int, list[bytes]] = {}
    for name, digit in labels.items():
        raw = (Path(a.mnist) / (name[:-4] + ".raw")).read_bytes()
        variants.setdefault(digit, []).append(raw)

    for gen in sorted(Path(a.generated).glob("*.raw")):
        digit = int(gen.stem.split("_")[0])
        pixels = gen.read_bytes()
        if len(pixels) != 784:
            print(f"{gen.name}: wrong length {len(pixels)}")
            continue
        Image.frombytes("L", (28, 28), pixels).save(gen.with_suffix(".png"))
        errs = [mae(pixels, v) for v in variants[digit]]
        print(f"{gen.name}: closest variant error {min(errs):.1f}, "
              f"mean error vs all {len(errs)} variants {sum(errs) / len(errs):.1f}")


if __name__ == "__main__":
    main()
