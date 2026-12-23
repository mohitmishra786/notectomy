#!/usr/bin/env python3
"""Remove comment text from .tex files before an arXiv upload (arXiv archives the source).

usage: strip_tex_comments.py DIR

For every .tex file under DIR, text after an unescaped % is removed, but the % itself
is kept, because a trailing % joins lines and removing it could change the output.
Lines that held only a comment are dropped. verbatim and lstlisting environments are
left untouched. Writes the files in place; run it on a copy.
"""

from __future__ import annotations

import os
import re
import sys

VERBATIM = re.compile(r"\\(begin|end)\{(verbatim|lstlisting)\}")


def comment_start(line: str) -> int:
    """Index of the first % not escaped by an odd number of backslashes, or -1."""
    for i, c in enumerate(line):
        if c == "%":
            n = 0
            j = i - 1
            while j >= 0 and line[j] == "\\":
                n += 1
                j -= 1
            if n % 2 == 0:
                return i
    return -1


def strip(text: str) -> str:
    out, inside = [], False
    for line in text.split("\n"):
        m = VERBATIM.search(line)
        if inside:
            out.append(line)
            if m and m.group(1) == "end":
                inside = False
            continue
        if m and m.group(1) == "begin" and "\\end{" + m.group(2) + "}" not in line:
            inside = True
            out.append(line)
            continue
        i = comment_start(line)
        if i < 0:
            out.append(line)
        elif line[:i].strip() == "":
            continue  # a whole-line comment
        else:
            out.append(line[: i + 1])  # keep the % so line joining is unchanged
    return "\n".join(out)


def main() -> int:
    root = sys.argv[1]
    changed = 0
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".tex"):
                p = os.path.join(d, f)
                s = open(p).read()
                t = strip(s)
                if t != s:
                    open(p, "w").write(t)
                    changed += 1
    print(f"stripped comments from {changed} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
