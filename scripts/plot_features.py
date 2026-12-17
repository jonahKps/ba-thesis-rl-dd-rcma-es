import argparse
import csv
import gzip
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def open_steps(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot observation features from training logs.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--env-id", type=int, default=0)
    parser.add_argument("--episode-id", type=int, default=None)
    parser.add_argument("--window", type=int, default=50,
                        help="Rolling-mean window (steps) for the episode plot.")
    parser.add_argument("--bins", type=int, default=500,
                        help="Number of non-overlapping bins for the training plot.")
    parser.add_argument("--max-points", type=int, default=10000,
                        help="Maximum number of displayed episode samples.")
    return parser.parse_args()


def inspect_log(path: Path, env_id: int) -> tuple[list[str], int, int, int]:
    """First pass: inspect the range without loading the entire CSV into RAM."""
    with open_steps(path) as file:
        reader = csv.DictReader(file)
        feature_names = [name for name in (reader.fieldnames or []) if name.startswith("obs_")]
        if not feature_names:
            raise ValueError("No observation features found in steps.csv.")

        first_step = None
        last_step = None
        count = 0

        for row in reader:
            if int(row["env_id"]) != env_id:
                continue
            step = int(row["global_step"])
            if last_step is not None and step < last_step:
                raise ValueError("Global steps must be ordered in steps.csv for streaming binning.")
            if first_step is None:
                first_step = step
            last_step = step
            count += 1

    if count == 0:
        raise ValueError(f"No training steps found for environment {env_id}.")
    return feature_names, first_step, last_step, count


def summarize_bucket(steps: list[int], samples: list[list[float]]) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(samples, dtype=np.float64)
    mean = np.mean(values, axis=0)
    lower, upper = np.percentile(values, [25, 75], axis=0)
    return float(np.mean(steps)), mean, lower, upper


def load_summaries(path: Path, env_id: int, episode_id: int | None,
                   feature_names: list[str], first_step: int, last_step: int,
                   n_bins: int):
    """Second pass: retain only one training bin and the selected episode."""
    bin_steps = []
    bin_samples = []
    bin_index = None
    summary_x = []
    summary_mean = []
    summary_lower = []
    summary_upper = []

    episode_x = []
    episode_samples = []
    denominator = max(1, last_step - first_step + 1)

    def flush_bin():
        if bin_steps:
            x, mean, lower, upper = summarize_bucket(bin_steps, bin_samples)
            summary_x.append(x)
            summary_mean.append(mean)
            summary_lower.append(lower)
            summary_upper.append(upper)

    with open_steps(path) as file:
        for row in csv.DictReader(file):
            if int(row["env_id"]) != env_id:
                continue

            step = int(row["global_step"])
            values = [float(row[name]) for name in feature_names]
            current_bin = min(n_bins - 1, (step - first_step) * n_bins // denominator)

            if bin_index is not None and current_bin != bin_index:
                flush_bin()
                bin_steps.clear()
                bin_samples.clear()
            bin_index = current_bin
            bin_steps.append(step)
            bin_samples.append(values)

            if episode_id is not None and int(row["episode_id"]) == episode_id:
                episode_x.append(int(row["episode_step"]))
                episode_samples.append(values)

    flush_bin()
    if episode_id is not None and not episode_x:
        raise ValueError(f"Episode {episode_id} not found for environment {env_id}.")

    return (
        np.asarray(summary_x), np.asarray(summary_mean),
        np.asarray(summary_lower), np.asarray(summary_upper),
        np.asarray(episode_x), np.asarray(episode_samples),
    )


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    indices = np.arange(len(values))
    starts = np.maximum(0, indices - window + 1)
    return (cumulative[indices + 1] - cumulative[starts]) / (indices - starts + 1)


def feature_axes(feature_names: list[str]):
    columns = 4
    rows = math.ceil(len(feature_names) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(17, 3.2 * rows), sharex=True)
    axes = np.asarray(axes).reshape(-1)
    for ax, name in zip(axes, feature_names):
        ax.set_title(name.removeprefix("obs_").replace("_", " "), fontsize=11)
        ax.grid(True, alpha=0.3)
    for ax in axes[len(feature_names):]:
        ax.set_visible(False)
    return fig, axes


def save_figure(fig, title: str, xlabel: str, output_path: Path) -> None:
    fig.suptitle(title, fontsize=16)
    fig.supxlabel(xlabel)
    fig.supylabel("Feature value")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_training(x: np.ndarray, mean: np.ndarray, lower: np.ndarray,
                  upper: np.ndarray, feature_names: list[str],
                  output_path: Path, env_id: int, bins: int) -> None:
    fig, axes = feature_axes(feature_names)
    for index, ax in enumerate(axes[:len(feature_names)]):
        ax.fill_between(x, lower[:, index], upper[:, index], alpha=0.2,
                        color="tab:blue", linewidth=0)
        ax.plot(x, mean[:, index], color="tab:blue", linewidth=1.3)
    save_figure(fig, f"Observation features during training - env {env_id}"
                f" (mean and IQR, {bins} bins)", "Global training step", output_path)


def plot_episode(x: np.ndarray, values: np.ndarray, feature_names: list[str],
                 output_path: Path, env_id: int, episode_id: int,
                 window: int, max_points: int) -> None:
    order = np.argsort(x, kind="stable")
    x = x[order]
    values = values[order]
    indices = np.arange(len(x))
    if len(indices) > max_points:
        indices = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))

    fig, axes = feature_axes(feature_names)
    for index, ax in enumerate(axes[:len(feature_names)]):
        raw = values[:, index]
        smoothed = moving_average(raw, window)
        ax.plot(x[indices], raw[indices], alpha=0.15, color="tab:blue", linewidth=0.6)
        ax.plot(x[indices], smoothed[indices], color="tab:blue", linewidth=1.4)
    save_figure(fig, f"Observation features - episode {episode_id}, env {env_id}"
                f" (rolling mean, window={window})", "Episode step", output_path)


def main() -> None:
    args = parse_args()
    if args.window < 1 or args.bins < 1 or args.max_points < 2:
        raise ValueError("Window and bins must be positive; max-points must be at least 2.")

    run_dir = args.run if args.run.is_absolute() else PROJECT_ROOT / args.run
    csv_path = run_dir / "steps.csv.gz" if (run_dir / "steps.csv.gz").exists() else run_dir / "steps.csv"
        
    feature_names, first_step, last_step, count = inspect_log(csv_path, args.env_id)

    x, mean, lower, upper, episode_x, episode_values = load_summaries(
        csv_path, args.env_id, args.episode_id, feature_names,
        first_step, last_step, args.bins,
    )
    output_dir = run_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_training(x, mean, lower, upper, feature_names,
                  output_dir / f"features_training_env{args.env_id}.png",
                  args.env_id, args.bins)
    if args.episode_id is not None:
        plot_episode(episode_x, episode_values, feature_names,
                     output_dir / f"features_episode{args.episode_id}_env{args.env_id}.png",
                     args.env_id, args.episode_id, args.window, args.max_points)

    print(f"Features plotted: {len(feature_names)}")
    print(f"Training steps (selected environment): {count}")
    if args.episode_id is not None:
        print(f"Selected episode: {args.episode_id}")
    print(f"Training bins with observations: {len(x)}")
    print(f"Plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
