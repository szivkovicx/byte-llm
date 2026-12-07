"""Download the plain-text extracts of several Wikipedia articles into one corpus file.

Titles come from a text file (one per line; blank lines and lines starting with '#' are
ignored) and/or repeated --title flags. Each article is written as a title line followed by its
text, and articles are separated by blank lines. The result is a plain corpus (no ### markers),
so the trainer treats every byte as a target.

Uses only the standard library. Example:
    python fetch_wikipedia.py --titles-file titles.txt --out corpus.txt --lang en
    python fetch_wikipedia.py --title "Byte" --title "Cat" --out corpus.txt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "byte-llm-example/0.1 (educational example; https://www.mediawiki.org/wiki/API)"


def fetch_extract(title: str, lang: str = "en") -> str | None:
    """Plain-text extract of one article, or None if the page does not exist."""
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,      # plain text, no HTML
        "exsectionformat": "plain",
        "redirects": 1,        # follow redirects such as "Byte" -> "Byte (disambiguation)"
        "titles": title,
        "format": "json",
        "formatversion": 2,
    }
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = _get_json_with_retry(req)
    page = data["query"]["pages"][0]
    if page.get("missing"):
        return None
    return page.get("extract", "")


def _get_json_with_retry(req: urllib.request.Request, attempts: int = 6) -> dict:
    """Retry rate-limit (429) and server (5xx) errors with exponential backoff."""
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == attempts - 1:
                raise
            wait = float(e.headers.get("Retry-After") or 2 ** (i + 1))
            print(f"  HTTP {e.code}, retrying in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def read_titles(path: Path) -> list[str]:
    titles = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            titles.append(line)
    return titles


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--title", action="append", default=[],
                   help="article title (repeatable)")
    p.add_argument("--titles-file", default=None,
                   help="text file with one title per line")
    p.add_argument("--lang", default="en")
    p.add_argument("--out", default="corpus.txt")
    p.add_argument("--delay", type=float, default=0.2,
                   help="seconds to wait between requests (be polite to the API)")
    a = p.parse_args()

    titles = list(a.title)
    if a.titles_file:
        titles += read_titles(Path(a.titles_file))
    # keep the first occurrence of each title, in order
    titles = list(dict.fromkeys(titles))
    if not titles:
        sys.exit("no titles given: use --title or --titles-file")

    parts, missing = [], []
    for i, title in enumerate(titles):
        if i and a.delay:
            time.sleep(a.delay)
        text = fetch_extract(title, a.lang)
        if text is None:
            missing.append(title)
            print(f"  skipped (not found): {title}", file=sys.stderr)
            continue
        text = text.strip()
        parts.append(f"{title}\n\n{text}")
        print(f"  [{len(parts):3d}] {title}: {len(text.encode('utf-8')):,} bytes")

    if not parts:
        sys.exit("none of the pages were found; nothing written")

    corpus = "\n\n\n".join(parts) + "\n"
    Path(a.out).write_text(corpus, encoding="utf-8")
    print(f"saved {len(corpus.encode('utf-8')):,} bytes from {len(parts)} of "
          f"{len(titles)} pages -> {a.out}")
    if missing:
        print(f"missing: {', '.join(missing)}")


if __name__ == "__main__":
    main()
