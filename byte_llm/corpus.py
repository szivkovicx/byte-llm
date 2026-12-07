"""Corpus formats for training, detected automatically from corpus.txt.

1. Plain corpus (no section markers). The whole file is one byte stream and every byte is
   a training target (text-to-text language modeling). File links are replaced in place by
   the linked file's bytes.

2. Supervised corpus (has `### input` / `### output` markers). Each input section followed
   by an output section is one example. A section can mix text and file links:

       ### input
       Describe this picture: ![cat](images/cat.bin)
       ### output
       An orange cat on a sofa.

   Every part is framed as  header (1 byte) | length (4 bytes, big-endian) | payload.
   Headers: 0x01 input text, 0x02 input file, 0x03 output text, 0x04 output file.
   Only output bytes are training targets. The model sees the input and predicts the output.

File links, relative to the corpus directory:
    [[file:path/to/file]]
    ![alt text](path/to/file)        local paths only (http/https links are ignored)

The five training modes are the kinds of supervised examples:
    text-to-text, file-to-text, text+file-to-text, file-to-file, text+file-to-file
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

MARK_IN = "### input"
MARK_OUT = "### output"
LEN_BYTES = 4
MAX_PART_BYTES = 2**32 - 1
HDR = {("in", "text"): 0x01, ("in", "file"): 0x02, ("out", "text"): 0x03, ("out", "file"): 0x04}
HDR_INV = {v: k for k, v in HDR.items()}
_KIND_ORDER = {"text": 0, "file": 1}
FILE_LINK = re.compile(r"\[\[file:([^\]]+)\]\]|!\[[^\]]*\]\((?!https?://)([^)\s]+)\)")


@dataclass
class Part:
    role: str  # "in" or "out"
    kind: str  # "text" or "file"
    data: bytes


@dataclass
class Example:
    inputs: list[Part]
    outputs: list[Part]
    line: int  # 1-based line of the '### input' marker

    @property
    def label(self) -> str:
        ins = "+".join(sorted({p.kind for p in self.inputs}, key=_KIND_ORDER.get)) or "none"
        outs = "+".join(sorted({p.kind for p in self.outputs}, key=_KIND_ORDER.get))
        return f"{ins}-to-{outs}"


@dataclass
class Corpus:
    mode: str  # "lm" or "supervised"
    stream: bytes = b""  # lm: the byte stream to model (file links expanded)
    expanded: bool = False  # lm: True if any file link was replaced
    examples: list[Example] = field(default_factory=list)


# ----------------------------------------------------------------------------- parsing


def _resolve(target: str, base: Path, lineno: int) -> Path:
    p = Path(target.strip())
    if not p.is_absolute():
        p = base / p
    if not p.is_file():
        raise FileNotFoundError(f"corpus line {lineno}: linked file not found: {p}")
    return p


def _parts_from_lines(
    lines: list[str], start_line: int, role: str, base: Path, strip: bool = True
) -> list[Part]:
    """Splits lines into text and file parts. Text between file links is kept together."""
    parts: list[Part] = []
    pending: list[str] = []

    def flush() -> None:
        text = "".join(pending)
        pending.clear()
        if strip:
            text = text.strip("\n")
        if text:
            parts.append(Part(role, "text", text.encode("utf-8")))

    for i, line in enumerate(lines):
        pos = 0
        for m in FILE_LINK.finditer(line):
            pending.append(line[pos:m.start()])
            flush()
            target = m.group(1) or m.group(2)
            path = _resolve(target, base, start_line + i)
            parts.append(Part(role, "file", path.read_bytes()))
            pos = m.end()
        pending.append(line[pos:])
        if i < len(lines) - 1:
            pending.append("\n")
    flush()
    return parts


def is_supervised(lines: list[str]) -> bool:
    return any(line.strip() in (MARK_IN, MARK_OUT) for line in lines)


def parse_supervised(lines: list[str], base: Path) -> list[Example]:
    sections: list[tuple[str, int, list[str]]] = []  # (role, first content line, lines)
    for i, line in enumerate(lines):
        s = line.strip()
        if s in (MARK_IN, MARK_OUT):
            role = "in" if s == MARK_IN else "out"
            sections.append((role, i + 2, []))
        elif not sections:
            if s:
                raise ValueError(f"corpus line {i + 1}: text before the first '{MARK_IN}' marker")
        else:
            sections[-1][2].append(line)

    examples: list[Example] = []
    k = 0
    while k < len(sections):
        role, ln, body = sections[k]
        if role != "in" or k + 1 >= len(sections) or sections[k + 1][0] != "out":
            raise ValueError(f"corpus line {ln - 1}: '{MARK_IN}' must be followed by '{MARK_OUT}'")
        _, out_ln, out_body = sections[k + 1]
        ins = _parts_from_lines(body, ln, "in", base)
        outs = _parts_from_lines(out_body, out_ln, "out", base)
        if not outs:
            raise ValueError(f"corpus line {out_ln - 1}: empty output section")
        examples.append(Example(ins, outs, ln - 1))
        k += 2
    return examples


def load_corpus(path: str | Path) -> Corpus:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if is_supervised(lines):
        return Corpus("supervised", examples=parse_supervised(lines, path.parent))
    parts = _parts_from_lines(lines, 1, "out", path.parent, strip=False)
    return Corpus(
        "lm",
        stream=b"".join(p.data for p in parts),
        expanded=FILE_LINK.search(text) is not None,
    )


# ----------------------------------------------------------------------------- framing


def frame(parts: list[Part]) -> tuple[bytes, bytes]:
    """Returns (framed bytes, loss flags). Flag 1 marks output bytes (headers included)."""
    data = bytearray()
    flags = bytearray()
    for p in parts:
        if len(p.data) > MAX_PART_BYTES:
            raise ValueError("part too large for a 4-byte length")
        chunk = bytes([HDR[(p.role, p.kind)]]) + len(p.data).to_bytes(LEN_BYTES, "big") + p.data
        data += chunk
        flag = 1 if p.role == "out" else 0
        flags += bytes([flag]) * len(chunk)
    return bytes(data), bytes(flags)


def parse_frames(buf: bytes) -> list[Part]:
    """Inverse of frame(). Raises ValueError on malformed input."""
    parts: list[Part] = []
    i = 0
    while i < len(buf):
        if i + 1 + LEN_BYTES > len(buf):
            raise ValueError("truncated frame header")
        if buf[i] not in HDR_INV:
            raise ValueError(f"unknown frame header 0x{buf[i]:02x} at offset {i}")
        role, kind = HDR_INV[buf[i]]
        n = int.from_bytes(buf[i + 1 : i + 1 + LEN_BYTES], "big")
        start = i + 1 + LEN_BYTES
        if start + n > len(buf):
            raise ValueError("truncated frame payload")
        parts.append(Part(role, kind, bytes(buf[start : start + n])))
        i = start + n
    return parts


def record_length(ex: Example) -> int:
    return len(frame(ex.inputs + ex.outputs)[0])


def suggest_block_size(corpus: Corpus, n_predict: int) -> int:
    """Smallest block size (multiple of 16) that fits every supervised example."""
    if corpus.mode == "lm" or not corpus.examples:
        return 256
    longest = max(record_length(ex) for ex in corpus.examples)
    return max(16, math.ceil(max(longest - n_predict, 1) / 16) * 16)
