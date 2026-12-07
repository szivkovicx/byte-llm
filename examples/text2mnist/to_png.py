"""Wrap generated raw pixels (784 bytes, 28x28 grayscale) into a PNG file.

    python to_png.py generated/3_0.raw generated/3_0.png

The model outputs only pixels; this step adds the PNG container so the file opens.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def raw_to_png(raw: bytes) -> Image.Image:
    if len(raw) != 28 * 28:
        raise ValueError(f"expected 784 bytes, got {len(raw)}")
    return Image.frombytes("L", (28, 28), raw)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    a = p.parse_args()
    raw_to_png(Path(a.src).read_bytes()).save(a.dst, format="PNG")
    print(f"wrote {a.dst}")


if __name__ == "__main__":
    main()
