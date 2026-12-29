# Deliverables (#30)

The course submission: a zip with the code, a two-page report and the slides (50 MB max).
`./deliverables/build.sh` rebuilds every PDF with pdflatex and both zips.

| File | What it is |
| --- | --- |
| `report/report_final.tex`, `slides/slides_final.tex` | Final version: every family, including training among obstacles and with sensor noise |
| `report/report.tex`, `slides/slides.tex` | Backup version: the empty-lot models only |
| `slides/figures/` | Figures used by the slides and the final report |
| `plot_training.py` | Draws `slides/figures/training_obstacles_noise.png` from the runs' monitor CSVs |
| `zip-README.md`, `zip-README-backup.md` | The README inside each zip |

The numbers come from `docs/results.md` ("Final runs: obstacles and sensor noise in training"),
the earlier sections it builds on, and the `evaluation-stable*/summary.csv` files of the runs in
the [`models-final` release](https://github.com/kovacsmate3/robust-autonomous-parking/releases/tag/models-final),
which also carries both built zips.
