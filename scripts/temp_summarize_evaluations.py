import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def format_ert(value: str) -> str:
    return f"{float(value):.2f}" if value else "n/a"


def improvement(original: str, ppo: str) -> str:
    if not original or not ppo or float(original) <= 0:
        return "n/a"

    return f"{100 * (1 - float(ppo) / float(original)):+.2f}%"


def format_success(row: dict, key: str) -> str:
    return f"{100 * float(row[key]):.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize evaluations of a trained model.")
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()

    evaluation_dir = args.evaluation
    if not evaluation_dir.is_absolute():
        evaluation_dir = PROJECT_ROOT / evaluation_dir

    summaries = []

    for path in sorted(evaluation_dir.glob("*/data/summary.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            rows = {row["method"]: row for row in csv.DictReader(file)}

        if not {"original", "ppo"} <= rows.keys():
            continue

        original, ppo = rows["original"], rows["ppo"]
        with (path.parent.parent / "config.json").open(encoding="utf-8") as file:
            config = json.load(file)
        if "strict_target_fitness_gap" in config:
            targets = [
                (f"abs {config['target_fitness_gap']:g}", "ert_evals", "success_rate"),
                (f"abs {config['strict_target_fitness_gap']:g}", "strict_ert_evals", "strict_success_rate"),
            ]
        else:
            targets = [
                (f"rel {config['target_fitness_ratio']:g}", "ert_evals", "success_rate"),
                (f"abs {config['target_fitness_gap']:g}", "absolute_ert_evals", "absolute_success_rate"),
            ]
        summaries.append((original["function"], int(original["dimension"]), path.parent.parent.name, original, ppo, targets))

    if not summaries:
        raise SystemExit(f"No paired evaluation summaries found in {evaluation_dir}")

    headers = ("Function", "Dim", "Evaluation", "Target", "Original ERT", "PPO ERT", "Gain", "SR (Orig/PPO)")
    table = [headers]

    for function, dimension, name, original, ppo, targets in sorted(summaries, key=lambda row: row[:3]):
        for target, ert_key, sr_key in targets:
            table.append((
                function, str(dimension), name, target,
                format_ert(original[ert_key]), format_ert(ppo[ert_key]),
                improvement(original[ert_key], ppo[ert_key]),
                f"{format_success(original, sr_key)}/{format_success(ppo, sr_key)}",
            ))

    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]

    for i, row in enumerate(table):
        print("  ".join(value.ljust(width) if j in (0, 2) else value.rjust(width)
                        for j, (value, width) in enumerate(zip(row, widths))))
        if i == 0:
            print("  ".join("-" * width for width in widths))


if __name__ == "__main__":
    main()
