#!/usr/bin/env bash
set -euo pipefail
for doc in paper supplement; do
  pdflatex -interaction=nonstopmode -halt-on-error "${doc}.tex"
  bibtex "${doc}" || true
  pdflatex -interaction=nonstopmode -halt-on-error "${doc}.tex"
  pdflatex -interaction=nonstopmode -halt-on-error "${doc}.tex"
done
cp -f paper.pdf ../paper.pdf
cp -f supplement.pdf ../supplement.pdf
echo "Built paper.pdf and supplement.pdf cleanly."
