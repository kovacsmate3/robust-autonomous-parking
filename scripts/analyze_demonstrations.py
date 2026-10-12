"""Generate baseline CSV/PNG reports, export transitions, and optionally verify replay."""

import argparse
from pathlib import Path

from autonomous_parking.data.demonstrations import export_transitions, load_episodes, replay_episode
from autonomous_parking.evaluation.human_baseline import save_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures/human_baseline")
    parser.add_argument("--export", type=Path, help="new pickle-free NPZ file")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    try:
        episodes = load_episodes(args.data)
        if args.replay:
            for episode in episodes:
                print(f"Replayed {replay_episode(episode)} steps: {episode['path']}")
        if args.export:
            export_transitions(episodes, args.export)
        summary = save_report(episodes, args.output)
        for group in summary:
            print(
                f"{group['participant']} / {group['controller']} / {group['level']}: "
                f"{group['successes']} successes, {group['attempts']} attempts, "
                f"{group['aborted_or_interrupted']} aborts"
            )
        print(f"Report: {args.output}")
    except (ValueError, OSError, AssertionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
