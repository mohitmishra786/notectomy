#!/usr/bin/env python3
"""Replace machine-specific paths in tracked files before the repository is made public.

usage: scrub_paths.py REPO [--check]

  <repo>   the absolute path of this checkout
  <tmp>    the macOS per-user temporary directory
  ~        any other path under the home directory

Text files are edited in place; .gz files are decompressed, edited and written back
with a fixed timestamp so the result is reproducible. Recorded history hashes are not
affected only if the replaced text lies inside what was hashed: check that before
scrubbing, and recompute the hashes afterwards.
With --check, report files that still contain a local path and exit 1 if any do.
"""

from __future__ import annotations

import gzip
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else sys.exit("usage: scrub_paths.py REPO [--check]")
HOME = os.path.expanduser("~")
RULES = [
    (re.escape(ROOT), "<repo>"),
    (r"(/private)?/var/folders/[A-Za-z0-9_]+/[A-Za-z0-9_+-]+/T", "<tmp>"),
    (re.escape(HOME), "~"),
]
PATTERN = re.compile("|".join(f"(?:{r})" for r, _ in RULES))


def scrub(text: str) -> str:
    for r, sub in RULES:
        text = re.sub(r, sub, text)
    return text


def tracked():
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"], capture_output=True, text=True).stdout
    return [f for f in out.split("\0") if f]


def main() -> int:
    check = "--check" in sys.argv
    changed, left = 0, []
    for rel in tracked():
        p = os.path.join(ROOT, rel)
        if rel.endswith(".gz"):
            raw = gzip.open(p, "rb").read()
        else:
            raw = open(p, "rb").read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue  # binary files (PDF, TLC .bin) are not edited
        if not PATTERN.search(text):
            continue
        if check:
            left.append(rel)
            continue
        new = scrub(text).encode("utf-8")
        if rel.endswith(".gz"):
            with open(p, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
                g.write(new)
        else:
            open(p, "wb").write(new)
        changed += 1
    if check:
        print("\n".join(left) if left else "no local paths in tracked files")
        return 1 if left else 0
    print(f"scrubbed {changed} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
