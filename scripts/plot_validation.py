
import argparse
from pathlib import Path

from ba_thesis_rl_dd_rcma_es.rl.validation import plot_validation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Plot PPO validation results.")
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run if args.run.is_absolute() else PROJECT_ROOT / args.run
    print(f"Plots saved to: {plot_validation(run_dir)}")


if __name__ == "__main__":
    main()
