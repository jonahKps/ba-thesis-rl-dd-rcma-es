from argparse import Namespace
import csv
import json
import math
import multiprocessing as mp
import tempfile
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm

from ba_thesis_rl_dd_rcma_es.problems import Problem
from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.optimizer.ddrcma_original import DdCma
from ba_thesis_rl_dd_rcma_es.rl.ppo import OptimizerPPO


VALIDATION_SEEDS = range(10000, 10020)
_VALIDATION_MODEL = None


def format_count(value) -> str:
    return f"{value:,.0f}".replace(",", " ")


def evaluate_ppo(args, model, problem, xmean0, sigma0,
                 feature_names, provider_classes) -> dict:
    env = DdRcmaEnv(
        func=problem,
        x_opt=problem.x_opt,
        xmean0=xmean0.copy(),
        sigma0=sigma0.copy(),
        feature_names=feature_names,
        provider_classes=provider_classes,
        max_evals=args.max_evals,
        target_fitness_gap=args.target_fitness_gap,
        target_fitness_ratio=args.target_fitness_ratio,
        f_opt=problem.f_opt,
        action_interval_scale=getattr(args, "action_interval_scale", 0.0),
        optimizer_kwargs={
            "lam": population_size(len(xmean0), getattr(args, "population_size_scale", 1.0)),
            "flg_covariance_cold_start": not args.disable_cold_start,
        },
        resample_initial_distribution=False,
    )

    try:
        observation, reset_info = env.reset()

        distance = float(reset_info["distance"])
        n_evals = int(reset_info["n_evals"])
        success = bool(reset_info["success"])
        done = reset_info["terminated"] or reset_info["truncated"]
        complexity_weight = int(reset_info["cold_start_evals"])
        # Each cold-start evaluation used rank (1, 1).
        complexity_sum = np.full(2, complexity_weight, dtype=float)
        if success:
            hits = np.flatnonzero(env.es.arf <= env.target_fvalue)
            n_evals = int(env.es.neval - len(env.es.arf) + hits[0] + 1)

        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action)

            # weight each action interval by the evaluations actually performed
            weight = int(info["step_n_evals"])
            complexity_sum += weight * np.array([info["k_plus"], info["k_minus"]])
            complexity_weight += weight

            success = bool(info["success"])
            n_evals = int(info["n_evals"])
            
            if success:
                hits = np.flatnonzero(env.es.arf <= env.target_fvalue)
                n_evals = int(env.es.neval - len(env.es.arf) + hits[0] + 1)
            
            distance = float(info["distance"])
            done = terminated or truncated

        mean_complexity = (complexity_sum / complexity_weight
                           if complexity_weight > 0 else [None, None])
        return {
            "success": int(success),
            "n_evals": n_evals,
            "final_distance": distance,
            "mean_k_plus": mean_complexity[0],
            "mean_k_minus": mean_complexity[1],
        }

    finally:
        env.close()


def evaluate_original(args, problem, xmean0, sigma0) -> dict:
    optimizer = DdCma(func=problem, xmean0=xmean0.copy(), sigma0=sigma0.copy(),
                      lam=population_size(len(xmean0), getattr(args, "population_size_scale", 1.0)),
                      flg_covariance_cold_start=not args.disable_cold_start)

    if args.target_fitness_gap is None:
        initial_fvalue = float(problem(xmean0.reshape((1, -1)))[0])
        target_fvalue = problem.f_opt + args.target_fitness_ratio * (initial_fvalue - problem.f_opt)
    else:
        target_fvalue = problem.f_opt + args.target_fitness_gap

    best_fitness = float("inf")
    success = False

    distance = float(np.linalg.norm(optimizer.xmean - problem.x_opt))

    while not success and optimizer.neval + optimizer.lam <= args.max_evals:
        optimizer.onestep()

        generation_best = float(np.min(optimizer.arf))
        best_fitness = min(best_fitness, generation_best)

        success = bool(best_fitness <= target_fvalue)

        distance = float(np.linalg.norm(optimizer.xmean - problem.x_opt))

    n_evals = int(optimizer.neval)

    if success:
        hits = np.flatnonzero(optimizer.arf <= target_fvalue)
        n_evals = int(optimizer.neval - len(optimizer.arf) + hits[0] + 1)

    return {"success": int(success), "n_evals": n_evals, "final_distance": distance}


def _initialize_validation_worker(model_path: str) -> None:
    """Load one frozen PPO snapshot per process (macOS-safe spawn)."""
    global _VALIDATION_MODEL

    import torch as th
    th.set_num_threads(1)

    _VALIDATION_MODEL = OptimizerPPO.load(model_path, device="cpu")
    _VALIDATION_MODEL.policy.set_training_mode(False)


def validation_seeds(args):
    start = getattr(args, "validation_seed", VALIDATION_SEEDS.start)
    count = getattr(args, "validation_runs_per_problem", len(VALIDATION_SEEDS))
    return range(start, start + count)


def validation_jobs(args):
    grid = getattr(args, "validation_problems", None)
    if grid is None:
        return [(None, seed, args) for seed in validation_seeds(args)]
    jobs = []
    for index, case in enumerate(grid["problems"]):
        case_args = Namespace(**{**vars(args), **case})
        for seed in validation_seeds(args):
            jobs.append((index, seed, case_args))
    return jobs


def _make_validation_problem(seed, args):
    np.random.seed(seed)
    problem = Problem(id_func=args.function, dim=args.dimension, seed=seed,
                      k_f=args.k_f, condition_number=args.condition_number)
    return problem, *problem.get_initial_distribution()


def _case_metadata(case_id, args):
    if case_id is None:
        return {}
    return {"case_id": case_id, "function": args.function, "dimension": args.dimension,
            "k_f": args.k_f, "condition_number": args.condition_number}


def _evaluate_original_job(job):
    case_id, seed, args = job
    problem, xmean0, sigma0 = _make_validation_problem(seed, args)
    np.random.seed(seed)
    result = evaluate_original(args, problem, xmean0, sigma0)
    return {"method": "original", "seed": seed, **_case_metadata(case_id, args), **result}


def _evaluate_validation_seed(job, feature_names, provider_classes, include_baseline):
    case_id, seed, args = job
    problem, xmean0, sigma0 = _make_validation_problem(seed, args)
    np.random.seed(seed)
    ppo_result = evaluate_ppo(args, _VALIDATION_MODEL, problem, xmean0, sigma0,
                              feature_names, provider_classes)
    results = [{"method": "ppo", "seed": seed, **_case_metadata(case_id, args), **ppo_result}]
    if include_baseline:
        results.append(_evaluate_original_job(job))
    return results


def run_original_validation(args):
    jobs = validation_jobs(args)
    with ProcessPoolExecutor(max_workers=args.n_envs, mp_context=mp.get_context("spawn")) as executor:
        return list(tqdm(executor.map(_evaluate_original_job, jobs), total=len(jobs),
                         desc="Original validation baseline", unit="run"))


def run_validation(args, model, feature_names, provider_classes,
                   include_baseline=False) -> list[dict]:
    # Each worker loads the frozen policy snapshot once for all its cases.
    with tempfile.TemporaryDirectory(prefix="ppo_validation_") as temp_dir:
        model_path = str(Path(temp_dir) / "model.zip")
        model.save(model_path)
        with ProcessPoolExecutor(
            max_workers=args.n_envs,
            mp_context=mp.get_context("spawn"),
            initializer=_initialize_validation_worker,
            initargs=(model_path,),
        ) as executor:
            batches = executor.map(_evaluate_validation_seed, validation_jobs(args),
                                   repeat(feature_names), repeat(provider_classes),
                                   repeat(include_baseline))
            return [row for batch in batches for row in batch]


def ert(rows):
    """Expected running time: failed attempts contribute their consumed evaluations."""
    successes = sum(int(row["success"]) for row in rows)
    return sum(int(row["n_evals"]) for row in rows) / successes if successes else math.inf


def validation_case_label(case_id):
    return f"({chr(97 + case_id)})" if 0 <= case_id < 26 else f"({case_id + 1})"


def case_erts(rows):
    groups = {}
    for row in rows:
        groups.setdefault(int(row["case_id"]), []).append(row)
    return {case: ert(group) for case, group in groups.items()}


def geometric_ert_ratio(results, baseline_erts):
    measured = case_erts(results)
    if not baseline_erts or measured.keys() != baseline_erts.keys():
        raise ValueError("Validation cases do not match original baseline.")
    if any(not math.isfinite(v) or v <= 0 for v in baseline_erts.values()):
        raise ValueError("Every original validation case needs a finite positive ERT.")
    if any(not math.isfinite(v) for v in measured.values()):
        return math.inf
    return math.exp(sum(math.log(measured[k] / baseline_erts[k]) for k in measured) / len(measured))


class ValidationTracker:
    COLUMNS = ["validation_index", "timestep", "optimizer_iterations", "optimizer_evals",
               "method", "seed", "success", "n_evals", "final_distance", "mean_k_plus", "mean_k_minus"]

    def __init__(self, args, run_dir, feature_names, provider_classes,
                 checkpoint=None):
        self.args = args
        self.run_dir = Path(run_dir)
        self.feature_names = feature_names
        self.provider_classes = provider_classes
        self.path = self.run_dir / "validation.csv"
        self.multi_problem = getattr(args, "validation_problems", None) is not None
        self.columns = self.COLUMNS + (["case_id", "function", "dimension", "k_f", "condition_number"]
                                      if self.multi_problem else [])
        self.expected_jobs = {(case, seed) for case, seed, _ in validation_jobs(args)}

        self.iteration_budget = getattr(args, "validation_total_optimizer_iterations", None)
        self.target_cursor = 0
        if self.iteration_budget is not None:
            start = int(checkpoint["optimizer_iterations"]) if checkpoint is not None else 0
            count = min(args.validation_count, self.iteration_budget)
            self.targets = [start + (i * self.iteration_budget + count - 1) // count
                            for i in range(1, count + 1)] if count else []
        else:
            start = int(checkpoint["num_timesteps"]) if checkpoint is not None else 0
            rollout_size = args.n_steps * args.n_envs
            total_rollouts = math.ceil(args.validation_total_timesteps / rollout_size)
            count = min(args.validation_count, total_rollouts)
            self.targets = [start + ((i * total_rollouts + count - 1) // count) * rollout_size
                            for i in range(1, count + 1)] if count else []

        self.rows = []

        if checkpoint is not None and self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            self.rows = [row for row in rows if int(row["timestep"]) <= checkpoint["num_timesteps"]]

            if len(self.rows) != len(rows):
                self._write_rows()

        indices = sorted({int(row["validation_index"]) for row in self.rows if row["method"] == "ppo"})

        if indices != list(range(1, len(indices) + 1)):
            raise ValueError("Invalid validation history.")

        self.next_index = len(indices) + 1
        self.initial_index = self.next_index
        self.best_score = None
        self.baseline_erts = {}
        if self.multi_problem and (self.targets or indices):
            baseline = [row for row in self.rows if row["method"] == "original"]
            if not baseline:
                if indices:
                    raise ValueError("Missing original validation baseline in history.")
                baseline = run_original_validation(args)
                self._check_results(baseline)
                self.rows.extend({"validation_index": 0, "timestep": 0, "optimizer_iterations": 0,
                                  "optimizer_evals": 0, **row} for row in baseline)
                self._write_rows()
            self._check_results(baseline)
            self.baseline_erts = case_erts(baseline)
            invalid = [case for case, value in self.baseline_erts.items()
                       if not math.isfinite(value) or value <= 0]
            if invalid:
                raise ValueError(f"Original baseline has no finite positive ERT for validation cases {invalid}. "
                                 "Increase max_evals or revise the validation set before training.")

        for index in indices:
            results = [row for row in self.rows if row["method"] == "ppo" and int(row["validation_index"]) == index]

            self._check_results(results)

            score = self._score(results)
            if self.best_score is None or score < self.best_score:
                self.best_score = score

    def _check_results(self, results):
        jobs = {(int(row["case_id"]) if self.multi_problem else None, int(row["seed"]))
                for row in results}
        if jobs != self.expected_jobs or len(results) != len(self.expected_jobs):
            raise ValueError("Incomplete or duplicate validation results.")

    def _score(self, results):
        successes = sum(int(row["success"]) for row in results)
        if self.multi_problem:
            return -successes, geometric_ert_ratio(results, self.baseline_erts)

        evaluations = [int(row["n_evals"]) if int(row["success"]) else self.args.max_evals for row in results]

        return -successes, float(np.median(evaluations))

    def _write_rows(self):
        temp_path = self.run_dir / "validation.tmp.csv"

        with temp_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns)
            writer.writeheader()
            writer.writerows(self.rows)

        temp_path.replace(self.path)

    def next_target(self):
        if self.target_cursor >= len(self.targets):
            return None
        return self.targets[self.target_cursor]

    def maybe_validate(self, model):
        current = model.optimizer_iterations if self.iteration_budget is not None else model.num_timesteps
        while self.next_target() is not None and current >= self.next_target():
            include_baseline = not self.multi_problem and not any(row["method"] == "original" for row in self.rows)

            started = perf_counter()
            results = run_validation(
                self.args, model, self.feature_names, self.provider_classes, include_baseline=include_baseline
            )

            duration = perf_counter() - started
            ppo_results = [row for row in results if row["method"] == "ppo"]
            self._check_results(ppo_results)
            score = self._score(ppo_results)

            improved = self.best_score is None or score < self.best_score
            if improved:
                temp_model = self.run_dir / "model_best.tmp.zip"
                model.save(str(temp_model))
                temp_model.replace(self.run_dir / "model_best.zip")
                self.best_score = score

            for result in results:
                is_ppo = result["method"] == "ppo"
                self.rows.append({"validation_index": self.next_index if is_ppo else 0,
                                  "timestep": model.num_timesteps if is_ppo else 0,
                                  "optimizer_iterations": model.optimizer_iterations if is_ppo else 0,
                                  "optimizer_evals": getattr(model, "optimizer_evals", None) if is_ppo else 0,
                                  **result})

            self._write_rows()

            # Evaluate once per actual PPO update, even if it crossed several targets.
            while self.next_target() is not None and current >= self.next_target():
                self.target_cursor += 1
            label = (f"{self.next_index}/{len(self.targets)}" if self.initial_index == 1
                     else str(self.next_index))
            if self.iteration_budget is not None:
                position = f"iter. {format_count(current)} | RL steps {format_count(model.num_timesteps)}"
            else:
                position = f"step {format_count(model.num_timesteps)}"

            evaluations = [int(row["n_evals"]) if int(row["success"]) else self.args.max_evals
                           for row in ppo_results]
            complexity = []
            for key in ("mean_k_plus", "mean_k_minus"):
                values = [row[key] for row in ppo_results if row[key] is not None]
                complexity.append(f"{np.mean(values):.2f}" if values else "n/a")

            metric = (f"ERT ratio {score[1]:.4f}" if self.multi_problem else
                      f"median evals {format_count(score[1])} | avg evals {format_count(np.mean(evaluations))}")
            message = (f"Validation {label} | {position} | successes {-score[0]}/{len(ppo_results)}"
                       f"{', ' if self.multi_problem else ' | '}{metric}")
            message += f" | {duration:.1f}s" + (" | BEST" if improved else "")
            if self.multi_problem:
                measured = case_erts(ppo_results)
                case_counts = {case: [0, 0] for case in measured}
                for row in ppo_results:
                    counts = case_counts[int(row["case_id"])]
                    counts[0] += int(row["success"])
                    counts[1] += 1
                ratios = [
                    f"{validation_case_label(case)} {case_counts[case][0]}/{case_counts[case][1]}, "
                    f"{measured[case] / self.baseline_erts[case]:.4f}"
                    for case in sorted(measured)
                ]
                for offset in range(0, len(ratios), 6):
                    message += "\n  " + " | ".join(ratios[offset:offset + 6])
            else:
                message += f" | avg k+ {complexity[0]} | avg k- {complexity[1]}"
            tqdm.write(message)

            self.next_index += 1


def plot_validation(run_dir: Path) -> Path:
    run_dir = Path(run_dir)

    with (run_dir / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)

    with (run_dir / "validation.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    max_evals = config["environment"]["max_evals"]
    groups = {}
    baseline = []

    for row in rows:
        if row["method"] == "original":
            baseline.append(row)
        elif row["method"] == "ppo":
            groups.setdefault(int(row["validation_index"]), []).append(row)

    if not groups:
        raise ValueError("No PPO validation results found.")

    def evaluation_values(data):
        return np.array([
            int(row["n_evals"]) if int(row["success"]) else max_evals
            for row in data
        ])

    use_iterations = config["training"].get("optimizer_iterations") is not None
    if config["experiment"].get("validation_set") is not None:
        baseline_erts = case_erts(baseline)
        steps, ratios, success_rates = [], [], []
        for index in sorted(groups):
            data = groups[index]
            steps.append(int(data[0]["optimizer_iterations" if use_iterations else "timestep"]))
            ratio = geometric_ert_ratio(data, baseline_erts)
            ratios.append(ratio if math.isfinite(ratio) else np.nan)
            success_rates.append(sum(int(row["success"]) for row in data) / len(data))

        fig, (ax, success_ax) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        ax.plot(steps, ratios, color="tab:blue", marker="o", label="PPO")
        ax.axhline(1.0, color="tab:orange", linestyle="--", label="Original dd-RCMA-ES")
        ax.set_ylabel("Geometric mean ERT ratio")
        ax.legend()
        if any(not math.isfinite(ratio) for ratio in ratios):
            ax.set_title("Gaps: at least one case has no successful run")
        success_ax.plot(steps, success_rates, color="tab:blue", marker="o")
        success_ax.set_ylim(0, 1.05)
        success_ax.set_ylabel("Success rate")
        success_ax.set_xlabel("Training optimizer iterations" if use_iterations else "Training timesteps")
        for axis in (ax, success_ax):
            axis.grid(True, alpha=0.3)
        fig.tight_layout()
        output_dir = run_dir / "plots"
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / "validation_ert_ratio.png", dpi=200)
        plt.close(fig)
        return output_dir

    steps, medians, lowers, uppers = [], [], [], []

    for index in sorted(groups):
        data = groups[index]
        values = evaluation_values(data)

        steps.append(int(data[0]["optimizer_iterations" if use_iterations else "timestep"]))
        medians.append(float(np.median(values)))
        lowers.append(float(np.percentile(values, 25)))
        uppers.append(float(np.percentile(values, 75)))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(steps, medians, color="tab:blue", label="PPO")
    ax.fill_between(steps, lowers, uppers, color="tab:blue", alpha=0.15)

    if baseline:
        baseline_median = float(np.median(evaluation_values(baseline)))
        ax.axhline(baseline_median, color="tab:orange", linestyle="--", label="Original dd-RCMA-ES")

    ax.set_xlabel("Training optimizer iterations" if use_iterations else "Training timesteps")
    ax.set_ylabel("Median function evaluations")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output_dir = run_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "validation_evaluations.png", dpi=200)
    plt.close(fig)

    return output_dir
