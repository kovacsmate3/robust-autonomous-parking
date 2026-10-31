# Audit of the v1 submission (ZIP, report, slides), 2026-10-31

Audited: `EIENAP9-parking-deliverable.zip` (1 539 252 bytes, built 2026-10-31 00:13), its
`report.pdf` (2 pages) and `slides.pdf` (10 slides). The v2 deliverable in this folder resolves
every finding marked "v2" in the last column; the PR body lists what changed.

## Provenance (what was audited, against what)

- The v1 ZIP is byte-identical to the asset `EIENAP9-parking-deliverable.zip` of the GitHub
  release `models-final` (adorjannm, 2026-10-31 00:17 +01:00). Its two PDFs are byte-identical
  to `deliverables/report/report_final.pdf` and `deliverables/slides/slides_final.pdf` on
  `origin/feature/final` (commits `39794aa` and `edabe50`, Adorján Nagy-Mohos, 2026-10-31
  00:31). The LaTeX sources of v1 are therefore in the repository (`report_final.tex`,
  `slides_final.tex`, `build.sh`, `plot_training.py` on that branch); the `Downloads/latex`
  folder is missing but was not needed. v2 starts from those sources.
- Two other drafts exist and are not the submission: the Marp deck of PR #69
  (`docs/slides.md`), and an unpushed local branch `feature/final-latex-deliverables`
  (issue #70, worktree `eienap9-final-deliverables-6a2581`, last commit 2026-10-30 19:08) with
  a report that uses the laptop replication in its Table 2 (53.3%). Two of the issues listed in
  the brief (the 73.0% / 53.3% mismatch in Table 2 and on C2, and a 70% empty page 2) describe
  that draft, not v1; the equivalent v1 issues are M1 and M8 below.
- Sources checked, as named in the brief: `docs/research-questions.md` and `docs/results.md`
  on `origin/feature/final-writeup` (#61), `docs/results-generated.md` on
  `origin/feature/final-tables` (#67), `docs/HANDOVER.md` on `origin/feature/final-handover`
  (#68), the summaries `results/*.md` on the laptop, and the code and configs on `origin/main`.
- A fourth source exists that the brief does not list: `docs/results.md` on
  `origin/feature/final` adds a section "Final runs: obstacles and sensor noise in training"
  and the table "Unseen scenes and sensor noise for the strict-scene families", recorded by
  adorjannm from his own machine on 2026-10-31 and backed by the `models-final` release
  (`models-obstacles-strict-150k.zip` 125 MB, `models-noise-training.zip` 214 MB,
  `strict-families-heldout-noise-evaluations.zip` 1.5 MB). PR #71 merged that branch into
  `main` on 2026-10-31 at 10:49, after this audit started, so the section is now on `main`.
  Those runs and evaluation folders are not in the laptop's `results/` tree, so none of their
  numbers can be reproduced here (see M1). The v1 `deliverables/` folder that #71 added
  (`report_final.tex`, `slides_final.tex`, `build.sh`, the v1 PDFs and slide figures) is
  replaced by this one; `plot_training.py` is kept because it draws the figure of slide B4.

Severity: **wrong** (a statement the sources contradict), **misleading** (true but likely to
be misread, or unverifiable), **missing** (required by the brief or the course and absent),
**cosmetic**.

## Findings

### Wrong

| # | Where | Finding | Source | v2 |
| --- | --- | --- | --- | --- |
| W1 | Report §4, first bullet | "73% stable with 4% collisions in the empty lot (every seed above every seed of any other empty-lot family)". False: the primary random-start family evaluated from the fixed start has seeds 51 / 77 / 76 stable, and 77 > 68 (the weakest strict-scene seed). | research-questions.md RQ3 Table 5 | v2 says "every seed above every seed of SAC+HER with the baseline reward" (51 / 53 / 41) |
| W2 | Report §3, "Algorithm" | "With the strict check, SAC+HER beats DDPG+HER in every scene we trained on". False on the #49 obstacle scene: at 150k steps DDPG+HER leads by the strict check (46.0% vs 35.7%); SAC+HER leads only by stable success (31.3% vs 24.7%, with one collapsed seed). | research-questions.md RQ2 Table D2; `results/evaluation-stable-obstacles-summary.md` | v2 says "by stable success" and names the scenes |
| W3 | Report §3 "SB3 default PPO never learns"; slide A2 "SB3 default PPO, 200k steps: 0% success" | Overstated. Measured: 1.3 ± 0.6% success (seeds 2 / 1 / 1) after 200k steps with `collision_reward: -5`; 0% only with the earlier -500 penalty (#14). | results.md "Baseline PPO (#14)" and its rerun | v2: "1.3% after 200k steps (0% with the original -500 crash penalty)" |
| W4 | ZIP | `uv run poe test` fails inside the archive: `tests/` is missing and `pyproject.toml` sets `testpaths = ["tests"]`, so pytest collects nothing (exit code 5). `scripts/train_obstacles.sh` is missing too (`build.sh` deletes it). The three configs the brief lists as missing (`curriculum.yaml`, `environment_obstacles.yaml`, `environment_obstacles_strict.yaml`) **are** in the v1 ZIP; `build.sh` drops them only from the backup ZIP. | `build.sh` on `origin/feature/final`; `unzip -l` | v2 ZIP carries `tests/` and `train_obstacles.sh`; `poe test` passes in the unpacked ZIP |
| W5 | Slide A1 | "16-ray LiDAR (20 m) when obstacles are used". The #49 obstacle scene (`environment_obstacles.yaml`, the `models-obstacles` release) uses a 60 m world-frame LiDAR; 20 m ego-frame is only `environment_obstacles_strict.yaml`. | configs on `origin/main` | v2 names both |

### Misleading

| # | Where | Finding | Source | v2 |
| --- | --- | --- | --- | --- |
| M1 | Report Table 2 (all held-out and noise cells of the strict-scene rows, the 5-car and noise cells of the random-start row, both obstacle rows, both noise-in-training rows), §3 "Randomization: obstacles" and "Sensor noise in training", §4 bullets 1–2; slides B3, C2, C3 | These numbers exist only in `docs/results.md` on `origin/feature/final` and in the `models-final` release. The brief's sources say the primary sets' held-out and noise scenes "were still being evaluated at submission and are not included" and carry the laptop replication instead: strict SAC+HER 53.3% on its training scene, 51.7 / 51.7 / 48.7 / 41.7 / 26.0 / 28.0% on the six held-out scenes, 64.0 / 55.3 / 4.0% at 1 / 2 / 5 m of noise, 8.3% collisions. The two sets do not contradict each other (73.0 vs 53.3 on the training scene is the between-machine spread the write-up reports as a finding), but a reader cannot tell which machine a cell comes from, and nothing in the v1 text says a second set exists. Not reproducible from the laptop's results tree. | research-questions.md "Not included at submission"; `results/evaluation-stable-strict-models-summary.md`; `origin/feature/final:docs/results.md` | **Decision taken (needs your confirmation):** v2 keeps adorjannm's primary numbers, marks every table cell and figure with its set (primary = adorjannm's machine; replication = laptop / teammate), puts the replication next to the primary row for the strict-scene SAC+HER, and states the spread. The PR flags the provenance. If you prefer the brief's rule literally ("sources win"), swap Table 2 to the replication rows; the LaTeX has both. |
| M2 | Report Table 2 vs §3 | The noise-in-training rows evaluate the noise-trained models clean ("Empty lot": 17.7 and 3.0% stable) while the text and slide B3 quote them on their training scene, with the training noise (19.0 and 4.0%). Both are in the source, but the two numbers for "the same model" are never reconciled. | `origin/feature/final:docs/results.md` | v2 keeps one number per model and says what it is |
| M3 | Report Table 1, strict-scene block | "DDPG+HER / DDPG" squeezes two models into one row with empty loose and collision cells; the "Speed at first touch" column is undefined and empty for four of the five strict-scene rows although the values exist (SAC 0.45, DDPG+HER 0.33, DDPG 0.14, PPO 0.23 m/s). The loose cells 22.0 and 14.0% are missing. | results.md final-comparison table | v2: one row per model, every cell filled, the column defined in the caption (median over the family's episodes with a loose touch) |
| M4 | Report and slides as a whole | The strict-scene and random-start families were trained twice (primary set on adorjannm's ROCm GPU; replications on the laptop's CPU/CUDA GPU with crash resumes and on a teammate's CPU) and the same seed differs by up to 28 stable points between machines; the write-up calls this a finding. v1 never mentions the replications, the resumes or the spread. | research-questions.md "Machines, crashes and resumes" | v2: one sentence in RQ1, a per-seed figure in the slides (C3), a limitation |
| M5 | Report Table 2 | The dagger "from random starts" marks only the 5-car, 10-cars-and-trees and random-start cells of the random-start row, but that family's noise cells (36.7 / 7.3) are from random starts too (its config keeps `random_start: true`); only "Empty lot 68.0" is the fixed start. | research-questions.md Table F; `origin/feature/final:docs/results.md` footnote 1 | v2 marks the whole row |
| M6 | Report §3 and §4, slide B3 | Two different "150k obstacle" SAC+HER families exist: v1's is the strict obstacle scene (`environment_obstacles_strict.yaml`, 20 m ego LiDAR, strict check, reverse parking; release `models-final`; 58.0% stable, seeds 78 / 28 / 68). The repository docs report another one on the #49 scene (`models-obstacles` release, `sac-her-obstacles-150k`: 31.3% stable, seeds 0 / 53 / 41). v1 names neither config, so a reader of the repository will conflate them. | research-questions.md Table D2; `origin/feature/final:docs/results.md` | v2 names the config and the release |
| M7 | Report Figure 1 | `training_obstacles_noise.png` is built by `plot_training.py` from `results/models/*-obstacles-strict-150k` and `*-strict-noise*` runs that exist only in the `models-final` release; it cannot be regenerated from the laptop's tree. Its caption ("strict check") does not say that the left panel's check includes reverse parking. | `origin/feature/final:deliverables/plot_training.py` | v2 drops it from the report (key frames instead); the slides keep the PNG on B4 with its provenance stated, since the runs are adorjannm's |
| M8 | Report page 2 | About a quarter of page 2 is empty (text ends at 78% of the page height); the only figure is the training curves above. No figure of the agents, no figure of RQ1. | render of the v1 PDF | v2: key-frame strip and outcome/speed figures on page 2 |
| M9 | Slides A2, B2, B3, C1 | The `poe report` figures are unreadable at slide size: A2 and B2 carry legends with 14 and 8 internal run names (`sac-her-c500-sb3defaults (3)`, `sac-her-strict@adorjan-models (3)`), log-axis ticks in 10^x form and 6-pt labels; C1's scatter has a 32-entry legend; B3's two panels are 4 cm wide. | render of the v1 PDF | v2: new curves with family names and slide-sized fonts; `poe report` figures only in the backup slides |
| M10 | Slide A3 | The lower third is empty; the slide has no visual. | render | v2: outcome breakdown figure |
| M11 | Report §4, bullet 1 | "most robust to noise ... 77% / 53%": true for the primary set only; the replication gives 64.0 / 55.3%. The ranking (strict-scene SAC+HER far above every loosely trained family) holds in both sets, which is the stronger statement. | research-questions.md RQ3 Table 7 | v2 says so |
| M12 | Slide C2 | "SAC+HER wins every column": true within v1's table (every row is SAC+HER or below it), but trivially so, since five of seven rows are SAC+HER variants. | — | v2 rewords: "a SAC+HER variant leads every column; the training strategy decides which" |

### Missing

| # | Where | Finding | v2 |
| --- | --- | --- | --- |
| X1 | Report header, slide footer, title slide | Course name, semester and university appear nowhere ("EIENAP9 – Introduction to Reinforcement Learning · Autumn semester 2026/27"); the slide footer shows only "n / N". | Added to the report header and to every slide's footer; title slide names the university and the course |
| X2 | Report | No references: HighwayEnv, Stable-Baselines3, PPO, SAC, DDPG, HER, the reference paper arXiv:2504.21071 named in the README. | Seven references added |
| X3 | Report | No team contributions. | Added (one line per member, as in the README/team plan) |
| X4 | Report, slides, ZIP | No visual of a trained agent anywhere (slide A1 has a 1.8 kB static frame); no GIFs, key frames, figures, result tables or figure scripts in the ZIP, so the code cannot be connected to the results. The 30 GIFs under `results/videos/` were rendered with each run's own termination, so the PPO and SAC+HER GIFs end at the first loose touch and show neither the drive-through nor the stop. | New `scripts/render_rollouts.py` plays the models under the stable protocol (camera fixed on the lot); key-frame strips in the report and slides; `media/` in the ZIP with the stable-protocol GIFs, the 30 original GIFs and a side-by-side comparison GIF |
| X5 | ZIP | `tests/`, `scripts/train_obstacles.sh`, the LaTeX sources, the figures and a README that lists the contents. | Added |
| X6 | Report | Where the models are (release names) and how to reproduce; v1 says only "see its README". | One "Reproduce" line with the release names |
| X7 | Slides | 10 slides for a 15-minute talk with three presenters; no "Questions" slide; no backup. | 14 slides (title, A1–A3, B1–B4, C1–C5, Questions) + 8 backup slides |

### Cosmetic

| # | Where | Finding | v2 |
| --- | --- | --- | --- |
| C1 | Report Table 1 | Every cell repeats "%" and "m/s"; the strict-scene SAC+HER row is bold on "Stable" only. | Units in the header |
| C2 | Report §1 | The episode limit (100 s, 500 steps) and the number of test seeds appear in "Metrics", not with the environment. | Moved |
| C3 | Slides | Title slide without university, course or lecturer; frame numbers "n / N" only. | Footer and title slide |
| C4 | Report Table 2 header | "Trained on" heads a column of family names. | "Model" |
| C5 | Report §5 | "the obstacle scene also accepts reverse parking" is unexplained (it is the strict obstacle scene, `reverse_parking: true`). | Explained |

## Numbers checked and found correct

Every other number in the v1 report and slides agrees with the sources:

- Table 1, empty-lot block (loose / strict / stable / collision / touch speed) for PPO 3M,
  SAC+HER, SAC, DDPG+HER, DDPG, and the strict-scene primary cells 85.0 / 75.7 / 73.0 / 4.3 /
  0.47, 26.0 / 19.7 / 17.7 / 35.3, 16.7 / 15.0 / 18.7, 5.7 / 5.7 / 20.0, 12.7 / 6.0 / 6.0 /
  74.3: `results/evaluation-stable-summary.md`, results.md final-comparison table,
  results-generated.md `evaluation-stable` family table.
- RQ1 text: 96.3% loose, median 9.53 m/s, 11.7 / 11.0% stable without HER; RQ2: 50% training
  success after 30k (SAC), 40k (DDPG), 820k (PPO); 60x budget; 27x; reward variants 69.7 and
  87.7% loose vs 91.0% (six baseline runs), 37.0–39.0% stable; random starts 36.7 → 48.0% and
  68.0% from the fixed start; curriculum 12.7 → 38.3% and 3.3 → 21.7%; velocity term 48.3 →
  73.0% stable and 30.0 → 4.3% collisions (primary).
- Slide A3 ranking table and the per-seed ranges (PPO 0% strict on every seed; SAC+HER 59–71%);
  McNemar p < 0.05 in all nine seed pairs (results-generated.md paired comparisons).
- Slide B1 hyperparameters (3 x 512, batch 1024, lr 1e-3, gamma 0.95, 50k steps, HER
  `n_sampled_goal: 4`, `future`), slide C1 (action noise 0.1, six held-out scenes, three noise
  levels, 100 fixed test seeds): `configs/*.yaml`, `evaluate.py`, `seeds.py`.
- Environment facts: observation features and scales, ±5 m/s², ±45°, 5 Hz, 100 s, reward
  weights `[1, 0.3, 0, 0, 0.02, 0.02]` and `[1, 0.3, 0.05, 0.05, 0.02, 0.02]`, crash -5, strict
  tolerances 1 m / 10° / 0.5 m/s, stable hold k=5: `parking_env.py`, `definitions.py`, configs.
- Numbers quoted from `origin/feature/final:docs/results.md` are internally consistent with
  that document (58.0 = mean of 78 / 28 / 68; 27.7 = mean of 53 / 30 / 0; 19.0 = mean of
  12 / 32 / 13; 76.7 / 53.0; 70.3 / 55.3 / 39.3; the "up to 53 points" seed spread), but see M1.

## Open points for the reviewer

1. M1: confirm that the primary-set held-out, noise, obstacle-strict and noise-in-training
   numbers (adorjannm's `models-final` release) stay in the report. They are reproducible from
   the release's `strict-families-heldout-noise-evaluations.zip` (1.5 MB), which this audit did
   not download.
2. PR #69 (Marp deck): the Beamer deck here supersedes it; adorjannm decides.
