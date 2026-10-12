"""Evaluate a saved BC policy on new scenarios using the human recording/metric contract."""

import argparse
from pathlib import Path

from autonomous_parking.agents.bc.policy import load_policy
from autonomous_parking.data.benchmark import load_benchmark, run_session
from autonomous_parking.data.demonstrations import load_episodes
from autonomous_parking.evaluation.human_baseline import save_report

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "configs/human_benchmark.yaml")
    parser.add_argument("--level", default="all")
    parser.add_argument("--seed-offset", type=int, default=10000)
    parser.add_argument("--participant", default="bc-policy")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--allow-seen-scenarios", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/demonstrations")
    args = parser.parse_args()
    try:
        policy = load_policy(args.model)
        base, scenarios = load_benchmark(args.benchmark, args.level, args.seed_offset)
        session = run_session(
            base,
            scenarios,
            args.output,
            participant=args.participant,
            controller="bc",
            policy=policy,
            episodes=args.episodes,
            max_steps=args.max_steps,
            allow_seen=args.allow_seen_scenarios,
        )
        save_report(load_episodes([session]), session / "report")
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
