# Contributing

How the three of us work in this repository.

## Workflow

1. **Start from an issue.** Every change belongs to a GitHub issue. Create one if it does not
   exist, and put it in the right milestone.
2. **Branch from `main`.** Name the branch `feature/<short-name>`, for example
   `feature/success-check`.
3. **Reference the issue in every commit.** End the subject line with the issue number:
   `Add stricter success check (#10)`.
4. **Check before pushing.** Run `uv run poe ci`, or run `uv run poe install-hooks` once and
   git runs it before every push.
5. **Open a pull request into `main`.** List `Closes #N` in the description for every issue
   the pull request completes.
6. **Get it reviewed.** Another teammate has to approve before anything is merged. Nobody
   merges their own work unreviewed.
7. **Merge with "Create a merge commit"**, then delete the branch. Do not squash: squashing
   folds the per-issue commits into one.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Integration branch. All work arrives here through reviewed pull requests. |
| `feature/<short-name>` | One feature or fix, branched from `main`. |

Never push directly to `main`.

## Commands

| Command | What it does |
| --- | --- |
| `uv sync` | Install the locked dependencies into `.venv` |
| `uv run poe ci` | Lint, tests and the headless environment check |
| `uv run poe install-hooks` | Run `poe ci` automatically before every `git push` |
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

- The environment must not contain anything specific to PPO, SAC or DDPG.
- All randomness in the environment goes through `self.np_random`, so that
  `env.reset(seed=...)` reproduces a scenario.
- Environment settings go in `configs/environment.yaml`; algorithm settings go in their own
  files.
- Experiment outputs go under `results/`. Git ignores their contents; do not commit models,
  logs or videos.

## Repository settings

This needs admin rights, so only the repository owner can apply it.

- **Protect `main` with a branch ruleset:** require a pull request, require one
  approval, dismiss stale approvals when new commits are pushed, and block force pushes and
  deletions. For a private repository in a personal account, GitHub offers rulesets only with
  GitHub Pro, which is free through the GitHub Student Developer Pack. Without it, the review
  rule is a team agreement that GitHub does not enforce.
