"""Collect replayable human demonstrations or explicitly labeled synthetic smoke data."""

import argparse
from pathlib import Path

from autonomous_parking.data.benchmark import load_benchmark, run_session

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", required=True, help="participant alias, not a real name")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "configs/human_benchmark.yaml")
    parser.add_argument("--level", default="easy", help="easy, medium, hard or all")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument(
        "--controller", choices=("keyboard", "random", "scripted"), default="keyboard"
    )
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "results/demonstrations")
    args = parser.parse_args()
    try:
        base, scenarios = load_benchmark(args.benchmark, args.level, args.seed_offset)
        run_session(
            base,
            scenarios,
            args.output,
            participant=args.participant,
            controller=args.controller,
            episodes=args.episodes,
            max_steps=args.max_steps,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print("Interrupted; complete transitions and the abort label were saved.")
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
