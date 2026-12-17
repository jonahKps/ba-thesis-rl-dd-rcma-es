import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHOD_LABELS = {
    "ppo": "PPO",
    "original": "Original",
}

METHOD_COLORS = {
    "ppo": "tab:blue",
    "original": "tab:orange",
}

MIN_ACTIVE_RUN_FRACTION = 0.1   # stop plotting complexity when fewer than 10% of runs remain active
ACTION_BIN_WIDTH = 5000

PANEL_WIDTH = 7.6
FIGURE_HEIGHT = 4.2


def figure_size(ncols: int = 1) -> tuple[float, float]:
    return (PANEL_WIDTH * ncols, FIGURE_HEIGHT)


def load_trajectories(path: Path, runs_path: Path) -> dict:
    """Load evaluation trajectories from a CSV file."""
    trajectories = defaultdict(list)

    with runs_path.open(newline="", encoding="utf-8") as file:
        initial_fvalues = {(row["method"], int(row["seed"])): float(row["initial_fvalue"]) for row in csv.DictReader(file)}

    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (row["method"], int(row["seed"]))
            k_plus = int(row["k_plus"]) if row["k_plus"] else None
            k_minus = int(row["k_minus"]) if row["k_minus"] else None

            trajectories[key].append({
                "n_evals": int(row["n_evals"]),
                "distance": float(row["distance"]),
                "k_plus": k_plus,
                "k_minus": k_minus,
                "k_total": k_plus + k_minus if k_plus is not None and k_minus is not None else None,
                "sigma": float(row["sigma"]) if row["sigma"] else None,
                "beta": float(row["beta"]) if row["beta"] else None,
                "condition_c": float(row["condition_c"]) if row["condition_c"] else None,
                "cone": float(row["cone"]) if row["cone"] else None,
                "cmu": float(row["cmu"]) if row["cmu"] else None,
                "cc": float(row["cc"]) if row["cc"] else None,
                "action_plus": float(row["action_plus"]) if row["action_plus"] else None,
                "action_minus": float(row["action_minus"]) if row["action_minus"] else None,
                "generation_best_fitness": (
                    float(row["generation_best_fitness"]) if row["generation_best_fitness"] else None
                ),
            })

    for key, rows in trajectories.items():
        rows.sort(key=lambda row: row["n_evals"])
    
        best_fitness = float("inf")
        initial_fvalue = initial_fvalues[key]

        for row in rows:
            value = row["generation_best_fitness"]

            if value is not None:
                best_fitness = min(best_fitness, value)
                row["fitness_gap"] = best_fitness
                row["relative_fitness_gap"] = best_fitness / initial_fvalue
            else:
                row["fitness_gap"] = None
                row["relative_fitness_gap"] = None

    return dict(trajectories)


def sample_trajectory(rows: list[dict], evaluations: np.ndarray,
                      column: str, extend: bool = True) -> np.ndarray:
    """Sample a trajectory at given evaluation points."""
    points = [row for row in rows if row[column] is not None]

    if not points:
        return np.full(len(evaluations), np.nan)

    x = np.array([row["n_evals"] for row in points])
    y = np.array([row[column] for row in points], dtype=float)

    # forward fill, i.e. use last known value for missing evaluations
    indices = np.searchsorted(x, evaluations, side="right") - 1
    values = y[np.clip(indices, 0, len(y) - 1)]
    values[indices < 0] = np.nan

    # do not extend beyond the end of an trajectory
    if not extend:
        values[evaluations > x[-1]] = np.nan

    return values


def active_statistics(tracks: list[list[dict]], evaluations: np.ndarray,
                      column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute median and interquartile range across evaluation trajectories."""
    values = np.array([sample_trajectory(rows, evaluations, column, extend=False) for rows in tracks])

    active_counts = np.sum(np.isfinite(values), axis=0)
    min_active = max(1, int(np.ceil(MIN_ACTIVE_RUN_FRACTION * len(tracks))))
    valid = active_counts >= min_active

    median = np.full(len(evaluations), np.nan)
    lower = np.full(len(evaluations), np.nan)
    upper = np.full(len(evaluations), np.nan)

    if np.any(valid):
        median[valid] = np.nanmedian(values[:, valid], axis=0)
        lower[valid] = np.nanpercentile(values[:, valid], 25, axis=0)
        upper[valid] = np.nanpercentile(values[:, valid], 75, axis=0)

    return median, lower, upper


def plot_convergence(trajectories: dict, output_dir: Path) -> None:
    """Plot median convergence with interquartile ranges."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows])

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        tracks = [rows for (name, _), rows in trajectories.items() if name == method]

        if not tracks:
            continue

        median, lower, upper = active_statistics(tracks, evaluations, "distance")
        color = METHOD_COLORS[method]

        ax.plot(evaluations, np.maximum(median, 1e-300), color=color, label=METHOD_LABELS[method])
        ax.fill_between(evaluations, np.maximum(lower, 1e-300), np.maximum(upper, 1e-300), color=color,
                        alpha=0.15, edgecolor="none", linewidth=0)

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Median distance to optimum")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "mean_distance.png", dpi=200)
    plt.close(fig)


def plot_complexity(trajectories: dict, output_dir: Path) -> None:
    """Plot median model complexity components across evaluation trajectories."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows if row["k_total"] is not None])

    if len(evaluations) == 0:
        return

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        tracks = [rows for (name, _), rows in trajectories.items() if name == method]

        if not tracks:
            continue

        for column, symbol, linestyle in (
            ("k_plus", r"$k_+$", "-"),
            ("k_minus", r"$k_-$", "--"),
        ):
            median, _, _ = active_statistics(tracks, evaluations, column)
            ax.plot(evaluations, median, color=METHOD_COLORS[method],
                    linestyle=linestyle, label=f"{METHOD_LABELS[method]} {symbol}")

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Median model complexity")
    ax.set_ylim(bottom=-0.1)
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)

    fig.tight_layout()
    fig.savefig(output_dir / "complexity.png", dpi=200)
    plt.close(fig)


def plot_total_complexity(trajectories: dict, output_dir: Path) -> None:
    """Plot median model complexity across evaluation trajectories."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows if row["k_total"] is not None])

    if len(evaluations) == 0:
        return

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        tracks = [rows for (name, _), rows in trajectories.items() if name == method]

        if not tracks:
            continue

        median, lower, upper = active_statistics(tracks, evaluations, "k_total")
        color = METHOD_COLORS[method]

        ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
        ax.fill_between(evaluations, lower, upper, color=color, alpha=0.15, edgecolor="none", linewidth=0)

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel(r"Median model complexity ($k = k_+ + k_-$)")
    ax.set_ylim(bottom=-0.1)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "complexity_total.png", dpi=200)
    plt.close(fig)


def plot_step_size_damping(trajectories: dict, output_dir: Path) -> None:
    """Plot median step-size and damping with interquartile ranges."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows])

    fig, axes = plt.subplots(1, 2, figsize=figure_size(2), sharex=True)

    for ax, column, ylabel in (
        (axes[0], "sigma", r"Step-size $\sigma$"),
        (axes[1], "beta", r"Damping factor $\beta$"),
    ):
        for method in ("ppo", "original"):
            tracks = [rows for (name, _), rows in trajectories.items() if name == method]

            if not tracks:
                continue

            median, lower, upper = active_statistics(tracks, evaluations, column)
            color = METHOD_COLORS[method]

            ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
            ax.fill_between(evaluations, lower, upper, color=color, alpha=0.15, edgecolor="none", linewidth=0)

        ax.set_xlabel("Function evaluations")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_yscale("log")

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / "step_size_damping.png", dpi=200)
    plt.close(fig)


def plot_condition_c(trajectories: dict, output_dir: Path) -> None:
    """Plot median condition number of C with interquartile range."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows])

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        tracks = [rows for (name, _), rows in trajectories.items() if name == method]

        if not tracks:
            continue

        median, lower, upper = active_statistics(tracks, evaluations, "condition_c")
        color = METHOD_COLORS[method]

        ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
        ax.fill_between(evaluations, lower, upper, color=color, alpha=0.15, edgecolor="none", linewidth=0)

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel(r"Condition number $\mathrm{cond}(C)$")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "condition_c.png", dpi=200)
    plt.close(fig)


def plot_covariance_learning(trajectories: dict, output_dir: Path) -> None:
    """Plot covariance adaptation parameters with interquartile ranges."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows])

    fig, axes = plt.subplots(1, 3, figsize=figure_size(3), sharex=True)

    for ax, column, ylabel in (
        (axes[0], "cone", r"Rank-one learning rate $c_1$"),
        (axes[1], "cmu", r"Rank-$\mu$ learning rate $c_\mu$"),
        (axes[2], "cc", r"Cumulation factor $c_c$"),
    ):
        for method in ("ppo", "original"):
            tracks = [rows for (name, _), rows in trajectories.items() if name == method]

            if not tracks:
                continue

            median, lower, upper = active_statistics(tracks, evaluations, column)
            color = METHOD_COLORS[method]

            ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
            ax.fill_between(evaluations, lower, upper, color=color, alpha=0.15, edgecolor="none", linewidth=0)

        ax.set_xlabel("Function evaluations")
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / "covariance_learning.png", dpi=200)
    plt.close(fig)



def plot_actions(trajectories: dict, output_dir: Path, config: dict) -> None:
    """Plot the distribution of actual PPO decisions in function-evaluation bins."""
    if config.get("action_logging") != "policy_decisions":
        print("Skipping action plot: evaluation does not identify actual policy decisions. Re-run evaluation.")
        return

    tracks = [rows for (method, _), rows in trajectories.items() if method == "ppo"]

    if not tracks:
        return

    max_evals = max(row["n_evals"] for rows in tracks for row in rows)
    n_bins = max_evals // ACTION_BIN_WIDTH + 1
    evaluations = (np.arange(n_bins) + 0.5) * ACTION_BIN_WIDTH
    min_active = max(1, int(np.ceil(MIN_ACTIVE_RUN_FRACTION * len(tracks))))

    fig, axes = plt.subplots(1, 2, figsize=figure_size(2), sharex=True)

    action_labels = {
        -1: ("Decrease", "tab:red"),
         0: ("Hold", "tab:gray"),
         1: ("Increase", "tab:green"),
    }

    for ax, column, ylabel in (
        (axes[0], "action_plus", r"Action $a_+$"),
        (axes[1], "action_minus", r"Action $a_-$"),
    ):
        counts = np.zeros((3, n_bins), dtype=int)
        active_counts = np.zeros(n_bins, dtype=int)

        for rows in tracks:
            active_bins = set()

            # Actions are logged after the first optimizer iteration.
            # Use the preceding row's evaluation count as the decision time.
            for previous, row in zip(rows, rows[1:]):
                action = row[column]

                if action is None:
                    continue

                if action not in action_labels:
                    raise ValueError(f"Invalid discrete action: {action}")

                bin_index = previous["n_evals"] // ACTION_BIN_WIDTH
                counts[int(action) + 1, bin_index] += 1
                active_bins.add(bin_index)

            for bin_index in active_bins:
                active_counts[bin_index] += 1

        totals = np.sum(counts, axis=0)
        valid = active_counts >= min_active

        for action, (label, color) in action_labels.items():
            fractions = np.divide(counts[action + 1], totals,
                                  out=np.full(n_bins, np.nan), where=valid)

            ax.plot(evaluations, 100 * fractions, color=color, label=label, linewidth=1.5)

        ax.set_xlabel("Function evaluations")
        ax.set_ylabel(f"{ylabel}: Fraction of policy decisions (%)")
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / "actions.png", dpi=200)
    plt.close(fig)



def plot_fitness(trajectories: dict, output_dir: Path) -> None:
    """Plot generation-best fitness with interquartile ranges."""
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows])

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        tracks = [rows for (name, _), rows in trajectories.items() if name == method]

        if not tracks:
            continue

        median, lower, upper = active_statistics(tracks, evaluations, "generation_best_fitness")

        color = METHOD_COLORS[method]

        ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
        ax.fill_between(
            evaluations, lower, upper, color=color,
            alpha=0.15, edgecolor="none", linewidth=0
        )

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel("Best fitness in generation")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "fitness_generation_best.png", dpi=200)
    plt.close(fig)



def plot_fitness_gap(trajectories: dict, target: float, output_dir: Path, relative: bool = False,
                     strict_target: float | None = None) -> None:
    """Plot absolute or relative best-so-far fitness gap across active evaluation runs."""
    column = "relative_fitness_gap" if relative else "fitness_gap"
    evaluations = np.unique([row["n_evals"] for rows in trajectories.values() for row in rows if row[column] is not None])

    if len(evaluations) == 0:
        return

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        tracks = [rows for (name, _), rows in trajectories.items() if name == method]

        if not tracks:
            continue

        median, lower, upper = active_statistics(tracks, evaluations, column)

        color = METHOD_COLORS[method]

        ax.plot(evaluations, np.maximum(median, 1e-300), color=color, label=METHOD_LABELS[method])
        ax.fill_between(evaluations, np.maximum(lower, 1e-300), np.maximum(upper, 1e-300),
                        color=color, alpha=0.15, edgecolor="none", linewidth=0)

    ax.axhline(target, color="gray", linestyle="--", linewidth=1, label=rf"Target $\varepsilon = {target:.0e}$")

    if strict_target is not None and strict_target != target:
        ax.axhline(strict_target, color="gray", linestyle=":", linewidth=1,
                   label=rf"Target $\varepsilon = {strict_target:.0e}$")

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel(r"Best-so-far fitness ratio $f_{\mathrm{best}} / f(m_0)$" if relative
                  else r"Best-so-far fitness gap $f_{\mathrm{best}} - f^*$")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / ("fitness_gap_relative.png" if relative else "fitness_gap_absolute.png"), dpi=200)
    plt.close(fig)



def plot_evaluations(runs_path: Path, output_dir: Path, relative: bool = False,
                     target: float | None = None, strict: bool = False) -> None:
    """Plot evaluations to the chosen target for successful runs."""
    methods = ("ppo", "original")
    evaluations = {method: [] for method in methods}
    success_column = "success" if relative else "absolute_success"
    evals_column = "target_hit_evals" if relative else "absolute_target_hit_evals"
    if target is not None:
        success_column = "strict_success" if strict else "success"
        evals_column = "strict_target_hit_evals" if strict else "target_hit_evals"

    with runs_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row[success_column]) == 1:
                evaluations[row["method"]].append(int(row[evals_column]))

    active_methods = [method for method in methods if evaluations[method]]
    if not active_methods:
        return

    fig, ax = plt.subplots(figsize=figure_size())

    bp = ax.boxplot(
        [evaluations[method] for method in active_methods],
        patch_artist=True,
        showmeans=False,
        showfliers=False,
        medianprops=dict(color="#555555", linewidth=1.5),
        widths=0.5,
    )

    for box, method in zip(bp["boxes"], active_methods):
        box.set_facecolor(METHOD_COLORS[method])
        box.set_alpha(0.4)

    ax.set_xticks(range(1, len(active_methods) + 1), [f"{METHOD_LABELS[method]} (n={len(evaluations[method])})" for method in active_methods])
    if target is not None:
        ax.set_ylabel(f"Function evaluations to absolute target {target:.0e}")
    else:
        ax.set_ylabel("Function evaluations to relative target" if relative else "Function evaluations to absolute target")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    filename = "evaluations_strict.png" if strict else ("evaluations_relative.png" if relative else "evaluations_absolute.png")
    fig.savefig(output_dir / filename, dpi=200)
    plt.close(fig)


def load_diagnostic_npz(path: Path) -> dict[str, np.ndarray]:
    """Load diagnostic arrays from a .npz file."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def get_paired_diagnostic_seeds(diagnostic_dir: Path) -> list[int]:
    """Return seeds for which both PPO and Original diagnostic files exist."""
    ppo_seeds = {
        int(path.stem.replace("ppo_seed", ""))
        for path in diagnostic_dir.glob("ppo_seed*.npz")
    }
    original_seeds = {
        int(path.stem.replace("original_seed", ""))
        for path in diagnostic_dir.glob("original_seed*.npz")
    }
    return sorted(ppo_seeds & original_seeds)


def sample_series(x: np.ndarray, y: np.ndarray, evaluations: np.ndarray, extend: bool = False) -> np.ndarray:
    """Sample a 1D series at given evaluation points using forward fill."""
    indices = np.searchsorted(x, evaluations, side="right") - 1
    values = y[np.clip(indices, 0, len(y) - 1)]
    values[indices < 0] = np.nan

    if not extend:
        values[evaluations > x[-1]] = np.nan

    return values


def active_statistics_from_arrays(series_list: list[np.ndarray], evaluations_list: list[np.ndarray],
                                  evaluations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute median and IQR for sampled 1D series across runs."""
    values = np.array([sample_series(x, y, evaluations, extend=False) for x, y in zip(evaluations_list, series_list)])

    active_counts = np.sum(np.isfinite(values), axis=0)
    min_active = max(1, int(np.ceil(MIN_ACTIVE_RUN_FRACTION * len(series_list))))
    valid = active_counts >= min_active

    median = np.full(len(evaluations), np.nan)
    lower = np.full(len(evaluations), np.nan)
    upper = np.full(len(evaluations), np.nan)

    if np.any(valid):
        median[valid] = np.nanmedian(values[:, valid], axis=0)
        lower[valid] = np.nanpercentile(values[:, valid], 25, axis=0)
        upper[valid] = np.nanpercentile(values[:, valid], 75, axis=0)

    return median, lower, upper


def plot_diagonal_d(diagnostic_dir: Path, output_dir: Path, seed: int | None = None) -> None:
    """Plot diagonal decoding entries D_ii for one paired diagnostic seed."""
    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    if not paired_seeds:
        return

    if seed is None:
        seed = paired_seeds[0]

    if seed not in paired_seeds:
        raise ValueError(f"Diagnostic seed {seed} is not available for both methods.")

    fig, axes = plt.subplots(1, 2, figsize=figure_size(2), sharex=True, sharey=True)

    for ax, method in zip(axes, ("ppo", "original")):
        data = load_diagnostic_npz(diagnostic_dir / f"{method}_seed{seed}.npz")

        ax.plot(data["n_evals"], data["D"], linewidth=1.0, alpha=0.8)

        ax.set_title(f"{METHOD_LABELS[method]} (seed {seed})")
        ax.set_xlabel("Function evaluations")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(r"Diagonal decoding entries $D_{ii}$")

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / f"diagonal_d_seed{seed}.png", dpi=200)
    plt.close(fig)


def plot_diagonal_d_ratio(diagnostic_dir: Path, output_dir: Path) -> None:
    """Plot the ratio of maximum to minimum D_ii across diagnostic runs."""
    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    if not paired_seeds:
        return

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        ratio_series = []
        evaluation_series = []

        for seed in paired_seeds:
            data = load_diagnostic_npz(diagnostic_dir / f"{method}_seed{seed}.npz")

            D = data["D"]
            ratio = np.max(D, axis=1) / np.min(D, axis=1)

            ratio_series.append(ratio)
            evaluation_series.append(data["n_evals"])

        evaluations = np.unique(np.concatenate(evaluation_series))

        median, lower, upper = active_statistics_from_arrays(ratio_series, evaluation_series, evaluations)

        color = METHOD_COLORS[method]

        ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
        ax.fill_between(
            evaluations, lower, upper,
            color=color, alpha=0.15,
            edgecolor="none", linewidth=0
        )

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel(r"Diagonal entry ratio $\frac{\max_i D_{ii}}{\min_i D_{ii}}$")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "diagonal_d_ratio.png", dpi=200)
    plt.close(fig)


def plot_diagonal_c(diagnostic_dir: Path, output_dir: Path, seed: int | None = None) -> None:
    """Plot covariance diagonal entries C_ii for one paired diagnostic seed."""
    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    if not paired_seeds:
        return

    if seed is None:
        seed = paired_seeds[0]

    if seed not in paired_seeds:
        raise ValueError(f"Diagnostic seed {seed} is not available for both methods.")

    fig, axes = plt.subplots(1, 2, figsize=figure_size(2), sharex=True, sharey=True)

    for ax, method in zip(axes, ("ppo", "original")):
        data = load_diagnostic_npz(diagnostic_dir / f"{method}_seed{seed}.npz")

        ax.plot(data["n_evals"], data["diagC"], linewidth=1.0, alpha=0.8)

        ax.set_title(f"{METHOD_LABELS[method]} (seed {seed})")
        ax.set_xlabel("Function evaluations")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(r"Covariance diagonal entries $C_{ii}$")

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / f"diagonal_c_seed{seed}.png", dpi=200)
    plt.close(fig)


def plot_diagonal_c_ratio(diagnostic_dir: Path, output_dir: Path) -> None:
    """Plot the ratio of maximum to minimum C_ii across diagnostic runs."""
    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    if not paired_seeds:
        return

    fig, ax = plt.subplots(figsize=figure_size())

    for method in ("ppo", "original"):
        ratio_series = []
        evaluation_series = []

        for seed in paired_seeds:
            data = load_diagnostic_npz(diagnostic_dir / f"{method}_seed{seed}.npz")

            diag_c = data["diagC"]
            ratio = np.max(diag_c, axis=1) / np.min(diag_c, axis=1)

            ratio_series.append(ratio)
            evaluation_series.append(data["n_evals"])

        evaluations = np.unique(np.concatenate(evaluation_series))

        median, lower, upper = active_statistics_from_arrays(ratio_series, evaluation_series, evaluations)

        color = METHOD_COLORS[method]

        ax.plot(evaluations, median,color=color, label=METHOD_LABELS[method])
        ax.fill_between(
            evaluations, lower, upper,
            color=color, alpha=0.15,
            edgecolor="none", linewidth=0
        )

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel(r"Diagonal entry ratio $\frac{\max_i C_{ii}}{\min_i C_{ii}}$")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "diagonal_c_ratio.png", dpi=200)
    plt.close(fig)


def plot_coordinate_std(diagnostic_dir: Path, output_dir: Path, seed: int | None = None) -> None:
    """Plot all coordinate-wise standard deviations sqrt(Sigma_ii) for one paired diagnostic seed."""
    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    if not paired_seeds:
        return

    if seed is None:
        seed = paired_seeds[0]

    if seed not in paired_seeds:
        raise ValueError(f"Diagnostic seed {seed} is not available for both methods.")

    ppo = load_diagnostic_npz(diagnostic_dir / f"ppo_seed{seed}.npz")
    original = load_diagnostic_npz(diagnostic_dir / f"original_seed{seed}.npz")

    fig, axes = plt.subplots(1, 2, figsize=figure_size(2), sharex=True, sharey=True)

    for ax, method, data in (
        (axes[0], "ppo", ppo),
        (axes[1], "original", original),
    ):
        ax.plot(data["n_evals"], data["coordinate_std"], linewidth=1.0, alpha=0.8)
        ax.set_title(f"{METHOD_LABELS[method]} (seed {seed})")
        ax.set_xlabel("Function evaluations")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(r"Coordinate-wise standard deviation $\sqrt{\Sigma_{ii}}$")

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / f"coordinate_std_seed{seed}.png", dpi=200)
    plt.close(fig)


def plot_coordinate_std_ratio(diagnostic_dir: Path, output_dir: Path) -> None:
    """Plot the ratio of largest to smallest coordinate-wise standard deviation across diagnostic runs."""
    fig, ax = plt.subplots(figsize=figure_size())

    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    has_data = False

    for method in ("ppo", "original"):
        ratio_series = []
        evaluation_series = []

        for seed in paired_seeds:
            data = load_diagnostic_npz(diagnostic_dir / f"{method}_seed{seed}.npz")

            coordinate_std = data["coordinate_std"]
            ratio = np.max(coordinate_std, axis=1) / np.min(coordinate_std, axis=1)

            ratio_series.append(ratio)
            evaluation_series.append(data["n_evals"])

        if not ratio_series:
            continue

        evaluations = np.unique(np.concatenate(evaluation_series))
        median, lower, upper = active_statistics_from_arrays(
            ratio_series, evaluation_series, evaluations
        )

        color = METHOD_COLORS[method]
        ax.plot(evaluations, median, color=color, label=METHOD_LABELS[method])
        ax.fill_between(
            evaluations, lower, upper,
            color=color, alpha=0.15,
            edgecolor="none", linewidth=0
        )

        has_data = True

    if not has_data:
        plt.close(fig)
        return

    ax.set_xlabel("Function evaluations")
    ax.set_ylabel(
        r"Coordinate-wise std ratio $\frac{\max_i(\sqrt{\Sigma_{ii}})}{\min_i(\sqrt{\Sigma_{ii}})}$"
    )
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "coordinate_std_ratio.png", dpi=200)
    plt.close(fig)


def plot_eigenvalues_c(diagnostic_dir: Path, output_dir: Path, seed: int | None = None) -> None:
    """Plot all eigenvalues of C for one paired diagnostic seed."""
    paired_seeds = get_paired_diagnostic_seeds(diagnostic_dir)

    if not paired_seeds:
        return

    if seed is None:
        seed = paired_seeds[0]

    if seed not in paired_seeds:
        raise ValueError(f"Diagnostic seed {seed} is not available for both methods.")

    fig, axes = plt.subplots(1, 2, figsize=figure_size(2), sharex=True, sharey=True)

    for ax, method in zip(axes, ("ppo", "original")):
        data = load_diagnostic_npz(
            diagnostic_dir / f"{method}_seed{seed}.npz"
        )

        ax.plot(
            data["n_evals"],
            data["S"],
            linewidth=1.0,
            alpha=0.8,
        )

        ax.set_title(f"{METHOD_LABELS[method]} (seed {seed})")
        ax.set_xlabel("Function evaluations")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(r"Eigenvalues of $C$ ($\lambda_i$)")

    axes[0].margins(x=0.02)
    axes[0].set_xlim(left=0)

    fig.tight_layout()
    fig.savefig(output_dir / f"eigenvalues_c_seed{seed}.png", dpi=200)
    plt.close(fig)


def plot_evaluation(evaluation_dir: Path) -> None:
    with (evaluation_dir / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)

    if config.get("kind") == "evaluation_batch":
        for case in config["cases"]:
            case_dir = evaluation_dir / case["evaluation"]
            if not (case_dir / "data" / "summary.csv").is_file():
                raise ValueError(f"Incomplete batch evaluation: {case_dir}")
            plot_evaluation(case_dir)
        return

    target_fitness_gap = float(config["target_fitness_gap"])
    runs_path = evaluation_dir / "data" / "runs.csv"

    trajectories = load_trajectories(evaluation_dir / "data" / "trajectories.csv", runs_path)

    if not trajectories:
        raise ValueError("No evaluation trajectories found.")
    
    plot_dir = evaluation_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    diagnostic_dir = evaluation_dir / "data" / "diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)

    if "strict_target_fitness_gap" in config:
        strict_target = float(config["strict_target_fitness_gap"])
        target_plots = [
            lambda: plot_fitness_gap(trajectories, target_fitness_gap, plot_dir, strict_target=strict_target),
            lambda: plot_evaluations(runs_path, plot_dir, target=target_fitness_gap),
            lambda: plot_evaluations(runs_path, plot_dir, target=strict_target, strict=True),
        ]
    else:
        # Preserve plotting of existing relative/absolute evaluation results.
        target_fitness_ratio = float(config["target_fitness_ratio"])
        target_plots = [
            lambda: plot_fitness_gap(trajectories, target_fitness_ratio, plot_dir, relative=True),
            lambda: plot_fitness_gap(trajectories, target_fitness_gap, plot_dir),
            lambda: plot_evaluations(runs_path, plot_dir, relative=True),
            lambda: plot_evaluations(runs_path, plot_dir),
        ]

    plot_functions = target_plots + [
        lambda: plot_convergence(trajectories, plot_dir),
        lambda: plot_fitness(trajectories, plot_dir),
        lambda: plot_complexity(trajectories, plot_dir),
        lambda: plot_total_complexity(trajectories, plot_dir),
        lambda: plot_step_size_damping(trajectories, plot_dir),
        lambda: plot_condition_c(trajectories, plot_dir),
        lambda: plot_covariance_learning(trajectories, plot_dir),
        lambda: plot_actions(trajectories, plot_dir, config),
        lambda: plot_diagonal_d(diagnostic_dir, plot_dir),
        lambda: plot_diagonal_d_ratio(diagnostic_dir, plot_dir),
        lambda: plot_diagonal_c(diagnostic_dir, plot_dir),
        lambda: plot_diagonal_c_ratio(diagnostic_dir, plot_dir),
        lambda: plot_coordinate_std(diagnostic_dir, plot_dir),
        lambda: plot_coordinate_std_ratio(diagnostic_dir, plot_dir),
        lambda: plot_eigenvalues_c(diagnostic_dir, plot_dir),
    ]

    for plot_fn in tqdm(plot_functions, desc="Generating plots", unit="plot"):
        plot_fn()

    print(f"\nPlots saved to: {evaluation_dir / 'plots'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot evaluation results or a batch.")
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    evaluation_dir = args.evaluation
    if not evaluation_dir.is_absolute():
        evaluation_dir = PROJECT_ROOT / evaluation_dir
    plot_evaluation(evaluation_dir)


if __name__ == "__main__":
    main()
