"""Classify MNIST images with a trained checkpoint and report accuracy.

The checkpoint reads the raw pixels of each image as input and writes the digit as text.
Accuracy is reported twice:
  - training images (variants the model was trained on): how well it fits them
  - held-out images (variants it never saw): how well it generalizes

    python evaluate.py --ckpt run/checkpoints/best.pt --mnist mnist --per-digit 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from byte_llm.corpus import Part  # noqa: E402
from byte_llm.inference import generate_record, load_model  # noqa: E402


def classify(model, raw: bytes) -> str:
    """Returns the predicted digit text, greedy decoding of the supervised output."""
    payload, _ = generate_record(
        model, [Part("in", "file", raw)], "text",
        max_bytes=8, temperature=0.0, top_k=None, mode="next",
    )
    return payload.decode("utf-8", errors="replace").strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--mnist", default=str(Path(__file__).parent / "mnist"))
    p.add_argument("--per-digit", type=int, default=10,
                   help="variants per digit used for training; the rest are held out")
    a = p.parse_args()

    mnist = Path(a.mnist)
    labels = json.loads((mnist / "labels.json").read_text())
    seen = {}
    splits = {"train": [], "held-out": []}
    for name, digit in sorted(labels.items(), key=lambda kv: (kv[1], kv[0])):
        k = seen.get(digit, 0)
        seen[digit] = k + 1
        splits["train" if k < a.per_digit else "held-out"].append((name, digit))

    model, _ = load_model(a.ckpt)
    for split, items in splits.items():
        correct = 0
        per_digit_ok: dict[int, int] = {}
        per_digit_n: dict[int, int] = {}
        wrong = []
        for name, digit in items:
            raw = (mnist / (name[:-4] + ".raw")).read_bytes()
            pred = classify(model, raw)
            per_digit_n[digit] = per_digit_n.get(digit, 0) + 1
            if pred == str(digit):
                correct += 1
                per_digit_ok[digit] = per_digit_ok.get(digit, 0) + 1
            else:
                wrong.append(f"{name} -> '{pred}'")
        print(f"{split}: {correct}/{len(items)} correct ({100 * correct / max(len(items), 1):.1f}%)")
        print("  per digit: " + "  ".join(
            f"{d}:{per_digit_ok.get(d, 0)}/{per_digit_n[d]}" for d in sorted(per_digit_n)))
        for w in wrong:
            print("  wrong:", w)


if __name__ == "__main__":
    main()
