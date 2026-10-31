#!/usr/bin/env bash
# Build the report and slide PDFs (pdflatex) and the two submission zips into deliverables/:
#   EIENAP9-parking-deliverable.zip        final version (report_final.pdf, slides_final.pdf)
#   EIENAP9-parking-deliverable-backup.zip empty-lot models only (report.pdf, slides.pdf)
set -euo pipefail
cd "$(dirname "$0")"
for tex in report/report.tex report/report_final.tex slides/slides.tex slides/slides_final.tex; do
  (cd "$(dirname "$tex")" && for _ in 1 2; do
    pdflatex -interaction=nonstopmode -halt-on-error "$(basename "$tex")" > /dev/null
  done)
done

package() {  # package <zip> <readme> <report pdf> <slides pdf> [files to leave out...]
  local zip=$1 readme=$2 report=$3 slides=$4 root=build/EIENAP9-parking
  shift 4
  rm -rf build && mkdir -p "$root"
  git -C .. archive HEAD src scripts configs pyproject.toml uv.lock .python-version | tar -x -C "$root"
  rm -f "$root/scripts/train_obstacles.sh" "${@/#/$root/}"
  cp "$readme" "$root/README.md"
  cp "$report" "$root/report.pdf"
  cp "$slides" "$root/slides.pdf"
  rm -f "$zip" && (cd build && zip -qr "../$zip" EIENAP9-parking)
  echo "$zip: $(du -h "$zip" | cut -f1)"
}
package EIENAP9-parking-deliverable.zip zip-README.md report/report_final.pdf slides/slides_final.pdf
package EIENAP9-parking-deliverable-backup.zip zip-README-backup.md report/report.pdf slides/slides.pdf \
  configs/environment_obstacles.yaml configs/environment_obstacles_strict.yaml configs/curriculum.yaml
rm -rf build
