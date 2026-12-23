#!/usr/bin/env bash
# Build dist/arxiv_submission.tar.gz and check that it compiles on its own to the same text as the paper.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$root/dist/arxiv_submission"
archive="$root/dist/arxiv_submission.tar.gz"

python3 "$root/scripts/scrub_paths.py" "$root" --check
"$root/scripts/build_paper.sh"

rm -rf "$stage" "$archive"
mkdir -p "$stage/figures"
cp "$root/paper/"{main.tex,main.bbl,numbers.tex} "$stage"
cp -R "$root/paper/sections" "$root/paper/tables" "$stage"
cp "$root/paper/figures/"*.pdf "$stage/figures"
python3 "$root/scripts/strip_tex_comments.py" "$stage"
(cd "$stage" && COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --uid 0 --gid 0 -czf "$archive" *)

# arXiv runs pdfLaTeX only; the .bbl supplies the references.
check="$(mktemp -d)"
trap 'rm -rf "$check"' EXIT
tar -xzf "$archive" -C "$check"
docker run --rm --network none -v "$check:/w" -w /w "${TEXLIVE_IMAGE:-texlive/texlive:latest-medium}" sh -c '
  for i in 1 2 3; do pdflatex -interaction=nonstopmode -halt-on-error main > build.txt || { tail -40 build.txt; exit 1; }; done
  if grep -E "Overfull|undefined" main.log; then exit 1; fi'
diff <(pdftotext "$root/paper/main.pdf" -) <(pdftotext "$check/main.pdf" -)
echo "archive compiles to the same text as paper/main.pdf"
tar -tzf "$archive"
