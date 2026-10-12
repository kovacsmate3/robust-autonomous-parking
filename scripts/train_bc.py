"""Train a BC policy from complete successful human parking demonstrations."""

import argparse
from pathlib import Path

from autonomous_parking.agents.bc.policy import save_policy, train_bc
from autonomous_parking.data.demonstrations import load_episodes

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/models/bc.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--allow-synthetic", action="store_true", help="smoke tests only")
    args = parser.parse_args()
    try:
        policy, history = train_bc(
            load_episodes(args.data),
            epochs=args.epochs,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_fraction=args.validation_fraction,
            allow_synthetic=args.allow_synthetic,
        )
        save_policy(policy, args.output, history)
        print(
            f"Model: {args.output}; best held-out action MSE: "
            f"{policy.metadata['best_validation_mse']:.6f}"
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
