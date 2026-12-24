import argparse
import csv
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def format_ert(value: str) -> str:
    return f"{float(value):.2f}" if value else "inf"


def improvement(original: str, ppo: str) -> str:
    # An empty ERT means zero successful runs in evaluate.py.
    orig = float(original) if original else math.inf
    agent = float(ppo) if ppo else math.inf
    if not math.isfinite(orig) or orig <= 0 or not math.isfinite(agent):
        return "n/a"
    return f"{100 * (1 - agent / orig):+.2f}%"


def format_success(row: dict, key: str) -> str:
    return f"{100 * float(row[key]):.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize evaluations of a trained model.")
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--target", choices=("primary", "strict", "both"), default="both",
                        help="Select target(s); for legacy evaluations these are relative/absolute.")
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
        # Read resolved parameters rather than guessing from directory names.
        summaries.append((original["function"], int(original["dimension"]),
                          config.get("k_f"), config.get("condition_number"),
                          original, ppo, targets))

    if not summaries:
        raise SystemExit(f"No paired evaluation summaries found in {evaluation_dir}")

    headers = ("Function", "Dim", "k_f", "Condition", "Target", "Original ERT", "PPO ERT", "Gain", "SR (Orig/PPO)")
    table = [headers]
    family_order = {name: i for i, name in enumerate((
        "sphere", "cigar", "rotated_cigar", "rotated_discus", "rotated_cigar_discus",
        "ellipsoid_cigar", "ellipsoid_cigar_discus",
    ))}

    def sort_key(row):
        function, dimension, k_f, condition = row[:4]
        return (family_order.get(function, len(family_order)), function, dimension,
                -1 if k_f is None else int(k_f), -1 if condition is None else float(condition))

    for function, dimension, k_f, condition, original, ppo, targets in sorted(summaries, key=sort_key):
        selected = targets if args.target == "both" else [targets[0 if args.target == "primary" else 1]]
        for target, ert_key, sr_key in selected:
            table.append((
                function, str(dimension), "--" if k_f is None else str(k_f),
                "--" if condition is None else f"{float(condition):g}", target,
                format_ert(original[ert_key]), format_ert(ppo[ert_key]),
                improvement(original[ert_key], ppo[ert_key]),
                f"{format_success(original, sr_key)}/{format_success(ppo, sr_key)}",
            ))

    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]

    for i, row in enumerate(table):
        print("  ".join(value.ljust(width) if j == 0 else value.rjust(width)
                        for j, (value, width) in enumerate(zip(row, widths))))
        if i == 0:
            print("  ".join("-" * width for width in widths))

    print(f"\nCompleted problem configurations: {len(summaries)}")
    if any(row[0] == "ellipsoid_cigar_discus" and row[3] is not None for row in summaries):
        print("For ellipsoid_cigar_discus, Condition refers to the rotated structure before diagonal scaling.")
    print("-- = parameter not exposed by the problem configuration; inf = zero successful runs.")
    print("Gain = 100 * (1 - PPO ERT / Original ERT); positive is better.")
    aggregate_path = evaluation_dir / "aggregate.json"
    if aggregate_path.is_file():
        with aggregate_path.open(encoding="utf-8") as file:
            aggregate = json.load(file)
        for key in ("primary", "strict"):
            if args.target not in (key, "both") or key not in aggregate:
                continue
            score = aggregate[key]
            ratio = score.get("geometric_ert_ratio")
            if ratio is None:
                print(f"{key}: geometric ERT ratio unavailable ({score.get('status', 'unknown')})")
            else:
                print(f"{key}: geometric ERT ratio = {ratio:.6f} (gain {100 * (1 - ratio):+.2f}%)")


if __name__ == "__main__":
    main()
