"""Datasets for training. Every item is (tokens uint8 [span], loss_mask uint8 [span]).

- Plain corpus: memory-mapped random windows over the byte stream. Mask is all ones.
- Supervised corpus: one zero-padded row per framed example. Mask marks the output bytes.
  Padding is never masked as a target, and the model is causal, so padding after an example
  cannot change its predictions.

The memmap is opened lazily in each worker, so spawn-based platforms (macOS, Windows)
don't copy the corpus into every worker.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .corpus import Example, frame, load_corpus


class ByteWindowDataset(Dataset):
    """Random (random=True) or sequential (random=False) windows over bytes [lo, hi)."""

    def __init__(self, path: str, lo: int, hi: int, span: int, random: bool):
        self.path = os.fspath(path)
        self.lo, self.hi, self.span = lo, hi, span
        self.random = random
        self.max_start = (hi - lo) - span  # last valid start offset, relative to lo
        if self.max_start < 0:
            raise ValueError(f"Byte range [{lo}, {hi}) too small for window span {span}")
        self._mm: np.memmap | None = None
        self._len = max(1, (hi - lo) // span)  # about one pass over the region per epoch

    def _memmap(self) -> np.memmap:
        if self._mm is None:  # opened lazily inside each worker process
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        return self._mm

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int):
        if self.random:
            # torch RNG is re-seeded per worker by the DataLoader, so windows differ across
            # workers and (because the main seed includes the rank) across DDP processes.
            start = int(torch.randint(0, self.max_start + 1, (1,)))
        else:
            start = (idx * self.span) % (self.max_start + 1)
        s = self.lo + start
        window = np.array(self._memmap()[s : s + self.span])  # copy out of the mmap
        return torch.from_numpy(window), torch.ones(self.span, dtype=torch.uint8)


class RowDataset(Dataset):
    """Fixed rows of tokens and loss masks. Wraps around if `min_len` exceeds the row count."""

    def __init__(self, tokens: torch.Tensor, mask: torch.Tensor, min_len: int = 1):
        self.tokens, self.mask = tokens, mask
        self._len = max(len(tokens), min_len)

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int):
        j = idx % len(self.tokens)
        return self.tokens[j], self.mask[j]


def supervised_rows(examples: list[Example], span: int):
    """Returns (tokens, mask, n_skipped). Examples longer than `span` are skipped."""
    rows, masks, skipped = [], [], 0
    for ex in examples:
        data, flags = frame(ex.inputs + ex.outputs)
        if len(data) > span:
            skipped += 1
            continue
        row = np.zeros(span, dtype=np.uint8)
        mask = np.zeros(span, dtype=np.uint8)
        row[: len(data)] = np.frombuffer(data, dtype=np.uint8)
        mask[: len(flags)] = np.frombuffer(flags, dtype=np.uint8)
        rows.append(row)
        masks.append(mask)
    if not rows:
        raise ValueError(f"no examples fit in span {span}; increase --block-size")
    return torch.from_numpy(np.stack(rows)), torch.from_numpy(np.stack(masks)), skipped


def build_datasets(
    data_path: str,
    span: int,
    val_fraction: float,
    batch_size: int,
    out_dir: Path,
) -> tuple[Dataset, Dataset, str]:
    """Returns (train_ds, val_ds, description). Validation is the tail of the data."""
    corpus = load_corpus(data_path)

    if corpus.mode == "lm":
        stream_path = os.fspath(data_path)
        if corpus.expanded:  # write the stream with file links resolved, once
            out_dir.mkdir(parents=True, exist_ok=True)
            stream_path = os.fspath(out_dir / "corpus_expanded.bin")
            Path(stream_path).write_bytes(corpus.stream)
        size = len(corpus.stream) if corpus.expanded else os.path.getsize(stream_path)
        # Validation gets at least two windows so small corpora still produce a val loss.
        val_bytes = max(int(size * val_fraction), 2 * span)
        if size - val_bytes < span:
            raise ValueError(
                f"corpus has {size} bytes; need at least {3 * span} for this block size. "
                "Use a larger file or a smaller --block-size."
            )
        split = size - val_bytes
        train_ds = ByteWindowDataset(stream_path, 0, split, span, random=True)
        val_ds = ByteWindowDataset(stream_path, split, size, span, random=False)
        desc = f"data: plain corpus, {size:,} bytes" + (" (file links expanded)" if corpus.expanded else "")
        return train_ds, val_ds, desc

    # supervised examples
    tokens, mask, skipped = supervised_rows(corpus.examples, span)
    R = len(tokens)
    counts: dict[str, int] = {}
    for ex in corpus.examples:
        counts[ex.label] = counts.get(ex.label, 0) + 1
    # Holding out a row removes that example from training entirely, which is harmful when the
    # corpus is small (each example may be a whole class). Below 50 rows, train on all of them and
    # validate on the same rows; the reported validation loss is then a fit measure, not held-out.
    MIN_ROWS_FOR_HOLDOUT = 50
    if R >= MIN_ROWS_FOR_HOLDOUT:
        n_val = min(max(1, round(R * val_fraction)), R - 1)
    else:
        n_val = 0
    if n_val:
        split = R - n_val
        train_ds = RowDataset(tokens[:split], mask[:split], min_len=batch_size)
        val_ds = RowDataset(tokens[split:], mask[split:])
    else:
        train_ds = RowDataset(tokens, mask, min_len=batch_size)
        val_ds = RowDataset(tokens, mask)
    modes = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    desc = f"data: supervised, {R} examples kept ({modes})"
    if not n_val:
        desc += "; too few rows to hold out, validation uses the training rows"
    if skipped:
        desc += f"; skipped {skipped} longer than span {span} (raise --block-size)"
    return train_ds, val_ds, desc
