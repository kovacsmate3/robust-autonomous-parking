# Contributing

How the three of us work in this repository.

## Workflow

1. **Start from an issue.** Every change belongs to a GitHub issue. Create one if it does not
   exist, and put it in the right milestone.
2. **Branch from `develop`.** Name the branch `feature/<short-name>`, for example
   `feature/baseline-reward`.
3. **Reference the issue in every commit.** End the subject line with the issue number:
   `Add baseline reward (#11)`.
4. **Check before pushing.** Run `uv run poe ci`.
5. **Open a pull request into `develop`.** List `Closes #N` in the description for every issue
   the pull request completes.
6. **Get it reviewed.** Another teammate has to approve before anything is merged. Nobody
   merges their own work unreviewed.
7. **Merge with "Create a merge commit"**, then delete the branch. Do not squash: squashing
   folds the per-issue commits into one.
8. **Close the issues** listed in the pull request if GitHub has not closed them (see
   [Repository settings](#repository-settings)).

## Branches

| Branch | Purpose |
| --- | --- |
| `develop` | Integration branch. All work arrives here through reviewed pull requests. |
| `feature/<short-name>` | One feature or fix, branched from `develop`. |
| `main` | Left untouched until the project is finished. Then one pull request brings `develop` into `main`. |

Never push directly to `develop` or `main`.

## Commands

| Command | What it does |
| --- | --- |
| `uv sync` | Install the locked dependencies into `.venv` |
| `uv run poe ci` | Lint, tests and the headless environment check |
| `uv run poe format` | Format the code and apply safe lint fixes |
| `uv run poe test` | Run the tests only |
| `uv run poe sim` | Open the simulation window |

## Dependencies

- Add a package with `uv add <package>` (`uv add --dev <package>` for development tools) and
  commit `pyproject.toml` and `uv.lock` together.
- **Do not change dependency versions while experiments that will be compared are running.**
  A different PyTorch or Gymnasium version between two runs makes the algorithm comparison
  unreliable. Update between experiment phases and note the versions used.

## Code rules

- The environment must not contain anything specific to PPO, SAC or DPO.
- All randomness in the environment goes through `self.np_random`, so that
  `env.reset(seed=...)` reproduces a scenario.
- Environment settings go in `configs/environment.yaml`; algorithm settings go in their own
  files.
- Experiment outputs go under `results/`. Git ignores their contents; do not commit models,
  logs or videos.

## Repository settings

These need admin rights, so only the repository owner can apply them.

- **Make `develop` the default branch.** GitHub closes an issue from `Closes #N` only when the
  pull request is merged into the default branch. Until this is set, close issues by hand
  after merging. It also makes new pull requests target `develop`.
- **Protect `develop` and `main` with a branch ruleset:** require a pull request, require one
  approval, dismiss stale approvals when new commits are pushed, and block force pushes and
  deletions. For a private repository in a personal account, GitHub offers rulesets only with
  GitHub Pro, which is free through the GitHub Student Developer Pack. Without it, the review
  rule is a team agreement that GitHub does not enforce.
