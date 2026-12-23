#!/usr/bin/env bash
# Build paper/main.pdf the way arXiv does (pdfLaTeX and BibTeX) in a TeX Live container.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp -R "$root/paper/." "$work"
docker run --rm --network none -v "$work:/w" -w /w "${TEXLIVE_IMAGE:-texlive/texlive:latest-medium}" sh -c '
  tex() { pdflatex -interaction=nonstopmode -halt-on-error main > build.txt || { tail -40 build.txt; exit 1; }; }
  tex && bibtex main && tex && tex
  if grep -E "Overfull|undefined|multiply defined|Warning--|Font Warning" main.log main.blg; then exit 1; fi'
cp "$work/main.pdf" "$work/main.bbl" "$root/paper/"
echo "wrote paper/main.pdf"
