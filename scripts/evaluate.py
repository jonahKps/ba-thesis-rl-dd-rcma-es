import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import csv
import copy
import math
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from ba_thesis_rl_dd_rcma_es.actions import ACTION_MODE
from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size, resolve_population_size_scale
from ba_thesis_rl_dd_rcma_es.config import parse_config_args, load_yaml_mapping, require_current_run_config
from ba_thesis_rl_dd_rcma_es.problem_sets import resolve_evaluation_set
from ba_thesis_rl_dd_rcma_es.features.eigenvalues import EIGENVALUE_FEATURE_MODE
from ba_thesis_rl_dd_rcma_es.features.disregarded import DISREGARDED_FEATURE_MODE
from ba_thesis_rl_dd_rcma_es.problems import Problem, PROBLEM_IDS, resolve_problem_parameters
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import COLD_START_MODE, DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.optimizer.ddrcma_original import DdCma
from ba_thesis_rl_dd_rcma_es.rl.ppo import OptimizerPPO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_EVALUATION_MODEL = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PPO-based and original dd-RCMA-ES.")

    # experiment args
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--function", choices=sorted(PROBLEM_IDS), default=None)
    parser.add_argument("--dimension", type=int, default=None)
    parser.add_argument("--evaluation-set", type=Path, default=None,
                        help="YAML grid of evaluation configurations.")
    parser.add_argument("--keep-diagnostics", action="store_true",
                        help="Keep raw diagnostic files after plotting (default: delete them).")
    parser.add_argument("--stochastic", action="store_true",
                        help="Sample PPO actions instead of using deterministic actions.")
    parser.add_argument("--k-f", type=int, default=None, help="Number of special directions (per side for Cigar-Discus and Ellipsoid Cigar-Discus; also low_rank_quartic; default: floor(ln(n))).")
    parser.add_argument("--condition-number", type=float, default=None, help="Condition number (rotated Cigar/Discus: default 1e6; rotated Cigar-Discus: 1e8; Ellipsoid Cigar-Discus: 1e4 before diagonal scaling).")
    parser.add_argument("--n-runs", type=int, default=20)
    parser.add_argument("--n-diagnostic-runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default="evaluations")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=8)

    # environment args
    parser.add_argument("--max-evals", type=int, default=None)
    parser.add_argument("--target-fitness-gap", type=float, default=1e-8,
                        help="Primary absolute fitness gap.")
    parser.add_argument("--strict-target-fitness-gap", type=float, default=1e-12,
                        help="Secondary absolute fitness gap and stopping target.")
    parser.add_argument("--disable-cold-start", action="store_true")
    parser.add_argument("--population-size-scale", type=float, default=None,
                        help="Use this population scale for both methods (default: saved training scale).")

    return parse_config_args(parser)


def validate_args(args: argparse.Namespace) -> None:
    if args.function is None or args.dimension is None:
        raise ValueError("Specify --function and --dimension, or --evaluation-set.")
    if args.dimension < 3:
        raise ValueError("Dimension must be at least 3 for two retained directions.")
    args.k_f, args.condition_number = resolve_problem_parameters(args.function, args.dimension, args.k_f, args.condition_number)
    if args.n_runs < 1:
        raise ValueError("n_runs must be positive.")
    if args.n_diagnostic_runs < 0:
        raise ValueError("n_diagnostic_runs must be non-negative.")
    if args.seed < 0 or args.seed + args.n_runs > 2**32:
        raise ValueError("Invalid seed range.")
    if args.max_evals < 1:
        raise ValueError("max_evals must be positive.")
    if args.population_size_scale is not None:
        if args.max_evals < population_size(args.dimension, args.population_size_scale):
            raise ValueError("max_evals must allow at least one generation.")
    if not np.isfinite(args.target_fitness_gap) or args.target_fitness_gap <= 0:
        raise ValueError("target_fitness_gap must be finite and positive.")
    if not np.isfinite(args.strict_target_fitness_gap) or not 0 < args.strict_target_fitness_gap <= args.target_fitness_gap:
        raise ValueError("strict_target_fitness_gap must be positive and no larger than target_fitness_gap.")
    if args.workers < 1:
        raise ValueError("workers must be positive.")
    if args.run_name is not None and (not args.run_name or Path(args.run_name).name != args.run_name
                                      or args.run_name in (".", "..")):
        raise ValueError("Invalid evaluation run name.")


def evaluation_root(args, model_path):
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    training_dir = model_path.parent
    if training_dir.name == "checkpoints":
        training_dir = training_dir.parent
    return output_dir / training_dir.name


def evaluation_name(args):
    name = args.run_name or f"{args.function}_{args.dimension}d"
    if args.run_name is None and args.function in ("rotated_cigar", "rotated_discus", "rotated_cigar_discus",
                                                     "ellipsoid_cigar_discus"):
        defaults = resolve_problem_parameters(args.function, args.dimension)
        if (args.k_f, args.condition_number) != defaults:
            name += f"_kf{args.k_f}_cond{args.condition_number!r}"
    if args.run_name is None and args.function == "low_rank_quartic":
        name += f"_kf{args.k_f}"
    return name


def create_output_directory(args: argparse.Namespace, model_path: Path) -> Path:
    root = getattr(args, "batch_dir", None) or evaluation_root(args, model_path)
    run_dir = root / evaluation_name(args)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "data" / "diagnostics").mkdir(parents=True)
    (run_dir / "plots").mkdir()
    return run_dir


def load_model_config(model_path: Path) -> dict:
    """Load the training config of a model."""
    run_dir = model_path.parent

    if run_dir.name == "checkpoints":
        run_dir = run_dir.parent

    with (run_dir / "config.json").open(encoding="utf-8") as file:
        return require_current_run_config(json.load(file))


def make_trajectory_row(args: argparse.Namespace, method: str, seed: int,
                        optimizer, distance: float, action=None) -> dict:
    """Collect scalar trajectory metrics from an optimizer."""
    model = optimizer.model

    return {
        "method": method,
        "function": args.function,
        "dimension": args.dimension,
        "seed": seed,
        "iteration": optimizer.t,
        "n_evals": optimizer.neval,
        "distance": distance,
        "k_plus": int(model.klong),
        "k_minus": int(model.kshort),
        "sigma": float(optimizer.sigma),
        "beta": float(optimizer.beta),
        "cone": float(model.cone),
        "cmu": float(model.cmu),
        "cc": float(model.cc),
        "condition_c": float(model.sqrt_condition_number ** 2),
        "c_update_enabled": int(optimizer.flg_c_update),
        "action_plus": float(action[0]) if action is not None else "",
        "action_minus": float(action[1]) if action is not None else "",
        "generation_best_fitness": float(np.min(optimizer.arf)) if optimizer.t > 0 else "",
    }


def write_trajectory(writer, row: dict) -> None:
    """Write a single evaluation step to the trajectory CSV."""
    writer.writerow(row)


def record_diagnostics(records: list[dict], optimizer) -> None:
    """Record a snapshot of the optimizer state."""
    records.append({
        "n_evals": optimizer.neval,
        "D": optimizer.D.copy(),
        "S": optimizer.model.S.copy(),
        "xmean": optimizer.xmean.copy(),
        "coordinate_std": optimizer.coordinate_std.copy(),
        "diagC": np.ones_like(optimizer.D) * optimizer.model.coordinate_std ** 2,
    })


def save_diagnostics(path: Path, records: list[dict]) -> None:
    """Save optimizer diagnostics to a NPZ file."""
    data = {
        key: np.stack([record[key] for record in records])
        for key in records[0]
    }
    np.savez_compressed(path, **data)


def make_result(method: str, args: argparse.Namespace, seed: int,
                steps: int, n_evals: int, distance: float, k_plus_values: list[int],
                k_minus_values: list[int], seconds: float, success: bool,
                target_hit_evals: int | None = None, strict_success: bool = False,
                strict_target_hit_evals: int | None = None, initial_fvalue: float | None = None) -> dict:
    """Create the summary of a single evaluation run."""
    return {
        "method": method,
        "function": args.function,
        "dimension": args.dimension,
        "seed": seed,
        "success": int(success),
        "strict_success": int(strict_success),
        "steps": steps,
        "n_evals": n_evals,
        "final_distance": distance,
        "mean_k_plus": float(np.mean(k_plus_values)) if k_plus_values else "",
        "mean_k_minus": float(np.mean(k_minus_values)) if k_minus_values else "",
        "seconds": seconds,
        "target_hit_evals": target_hit_evals if target_hit_evals is not None else "",
        "strict_target_hit_evals": strict_target_hit_evals if strict_target_hit_evals is not None else "",
        "initial_fvalue": initial_fvalue if initial_fvalue is not None else "",
    }


def evaluate_ppo(args: argparse.Namespace, model, problem: Problem,
                 xmean0, sigma0, feature_names: list[str], provider_classes: list[type],
                 cold_start: bool, seed: int, writer, diagnostic_dir: Path | None = None) -> dict:
    """Evaluate a trained PPO policy on a single run."""
    start = time.perf_counter()

    initial_fvalue = float(problem(xmean0.reshape((1, -1)))[0])
    primary_target_fvalue = problem.f_opt + args.target_fitness_gap
    strict_target_fvalue = problem.f_opt + args.strict_target_fitness_gap

    env = DdRcmaEnv(
        func=problem,
        x_opt=problem.x_opt,
        xmean0=xmean0.copy(),
        sigma0=sigma0.copy(),
        feature_names=feature_names,
        provider_classes=provider_classes,
        max_evals=args.max_evals,
        target_fitness_gap=args.strict_target_fitness_gap,
        f_opt=problem.f_opt,
        action_interval_scale=args.action_interval_scale,
        optimizer_kwargs={
            "lam": population_size(args.dimension, args.population_size_scale),
            "flg_covariance_cold_start": cold_start,
        },
    )

    try:
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError("Model observation space does not match evaluation environment.")

        steps = 0
        n_evals = 0
        distance = float(np.linalg.norm(xmean0 - problem.x_opt))
        k_plus_values = []
        k_minus_values = []
        diagnostics = [] if diagnostic_dir is not None else None
        
        def on_initial():
            if diagnostics is not None:
                record_diagnostics(diagnostics, env.es)
            write_trajectory(writer, make_trajectory_row(args, "ppo", seed, env.es, distance))

        success = False
        strict_success = False
        done = False
        target_hit_evals = None
        strict_target_hit_evals = None

        def on_iteration(info, action):
            nonlocal success, strict_success, target_hit_evals, strict_target_hit_evals
            nonlocal steps, n_evals, distance

            if not info["failure_reason"]:
                if not success:
                    hits = np.flatnonzero(env.es.arf <= primary_target_fvalue)
                    if len(hits):
                        success = True
                        target_hit_evals = int(env.es.neval - len(env.es.arf) + hits[0] + 1)

                if not strict_success:
                    hits = np.flatnonzero(env.es.arf <= strict_target_fvalue)
                    if len(hits):
                        strict_success = True
                        strict_target_hit_evals = int(env.es.neval - len(env.es.arf) + hits[0] + 1)

            steps += 1
            n_evals = int(info["n_evals"])
            distance = float(info["distance"])

            k_plus = int(info["k_plus"])
            k_minus = int(info["k_minus"])

            k_plus_values.append(k_plus)
            k_minus_values.append(k_minus)

            # Log only actual policy decisions; internal iterations have no action.
            write_trajectory(writer, make_trajectory_row(args, "ppo", seed, env.es, distance, action))

            if diagnostics is not None:
                record_diagnostics(diagnostics, env.es)

        observation, reset_info = env.reset(seed=seed, on_iteration=on_iteration,
                                            on_initial=on_initial)
        done = reset_info["terminated"] or reset_info["truncated"]
        if args.stochastic:
            torch.manual_seed(2**32 + seed)

        while not done:
            action, _ = model.predict(observation, deterministic=not args.stochastic)
            observation, _, terminated, truncated, info = env.step(action, on_iteration=on_iteration)
            done = bool(terminated or truncated)

        seconds = time.perf_counter() - start

        if diagnostics is not None:
            save_diagnostics(diagnostic_dir / f"ppo_seed{seed}.npz", diagnostics)

        return make_result(
            "ppo", args, seed, steps, n_evals, distance,
            k_plus_values, k_minus_values, seconds, success,
            target_hit_evals=target_hit_evals, strict_success=strict_success,
            strict_target_hit_evals=strict_target_hit_evals, initial_fvalue=initial_fvalue,
        )

    finally:
        env.close()


def evaluate_original(args: argparse.Namespace, problem: Problem,
                      xmean0, sigma0, cold_start: bool, seed: int, writer,
                      diagnostic_dir: Path | None = None) -> dict:
    """Evaluate the original dd-RCMA-ES on a single run."""
    np.random.seed(seed)
    start = time.perf_counter()

    optimizer = DdCma(
        func=problem,
        xmean0=xmean0.copy(),
        sigma0=sigma0.copy(),
        lam=population_size(args.dimension, args.population_size_scale),
        flg_covariance_cold_start=cold_start,
    )
    
    initial_fvalue = float(problem(xmean0.reshape((1, -1)))[0])
    primary_target_fvalue = problem.f_opt + args.target_fitness_gap
    strict_target_fvalue = problem.f_opt + args.strict_target_fitness_gap

    success = False
    strict_success = False
    target_hit_evals = None
    strict_target_hit_evals = None

    distance = float(np.linalg.norm(optimizer.xmean - problem.x_opt))
    k_plus_values = []
    k_minus_values = []
    diagnostics = [] if diagnostic_dir is not None else None

    if diagnostics is not None:
        record_diagnostics(diagnostics, optimizer)

    write_trajectory(writer, make_trajectory_row(args, "original", seed, optimizer, distance))

    while not (success and strict_success) and optimizer.neval + optimizer.lam <= args.max_evals:
        optimizer.onestep()

        if not success:
            hits = np.flatnonzero(optimizer.arf <= primary_target_fvalue)
            if len(hits):
                success = True
                target_hit_evals = int(optimizer.neval - len(optimizer.arf) + hits[0] + 1)

        if not strict_success:
            hits = np.flatnonzero(optimizer.arf <= strict_target_fvalue)
            if len(hits):
                strict_success = True
                strict_target_hit_evals = int(optimizer.neval - len(optimizer.arf) + hits[0] + 1)

        distance = float(np.linalg.norm(optimizer.xmean - problem.x_opt))

        k_plus = int(optimizer.model.klong)
        k_minus = int(optimizer.model.kshort)

        k_plus_values.append(k_plus)
        k_minus_values.append(k_minus)

        write_trajectory(writer, make_trajectory_row(args, "original", seed, optimizer, distance))
        
        if diagnostics is not None:
            record_diagnostics(diagnostics, optimizer)
    
    seconds = time.perf_counter() - start

    if diagnostics is not None:
        save_diagnostics(diagnostic_dir / f"original_seed{seed}.npz", diagnostics)

    return make_result(
        "original", args, seed, optimizer.t, optimizer.neval, distance,
        k_plus_values, k_minus_values, seconds, success, target_hit_evals=target_hit_evals,
        strict_success=strict_success, strict_target_hit_evals=strict_target_hit_evals, initial_fvalue=initial_fvalue,
    )


def _initialize_evaluation_worker(model_path: str, device: str) -> None:
    """Load one independent PPO model per worker."""
    global _EVALUATION_MODEL

    import torch as th
    th.set_num_threads(1)

    _EVALUATION_MODEL = OptimizerPPO.load(
        model_path, device=device
    )
    _EVALUATION_MODEL.policy.set_training_mode(False)


def _evaluate_seed(run_index: int, args: argparse.Namespace, feature_names: list[str], provider_classes: list[type],
    cold_start: bool, trajectory_columns: list[str], temporary_dir: Path, diagnostic_root: Path) -> tuple[dict, dict, Path]:
    """Evaluate PPO and Original for one seed."""
    seed = args.seed + run_index

    np.random.seed(seed)

    problem = Problem(id_func=args.function, dim=args.dimension, seed=seed, k_f=args.k_f, condition_number=args.condition_number)
    xmean0, sigma0 = problem.get_initial_distribution()

    diagnostic_dir = (diagnostic_root if run_index < min(args.n_diagnostic_runs, args.n_runs) else None)

    temporary_path = temporary_dir / f"seed{seed}.csv"

    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=trajectory_columns)

        ppo_result = evaluate_ppo(
            args, _EVALUATION_MODEL, problem, xmean0, sigma0,
            feature_names, provider_classes, cold_start,
            seed, writer, diagnostic_dir,
        )

        original_result = evaluate_original(
            args, problem, xmean0, sigma0, cold_start,
            seed, writer, diagnostic_dir,
        )

    return ppo_result, original_result, temporary_path


def summarize(args: argparse.Namespace, results: list[dict]) -> list[dict]:
    """Summarize evaluation results for PPO and the original dd-RCMA-ES."""
    summaries = []

    for method in ("ppo", "original"):
        rows = [row for row in results if row["method"] == method]
        successful = [row for row in rows if row["success"]]
        strict_successful = [row for row in rows if row["strict_success"]]

        ert = (
            sum(row["target_hit_evals"] if row["success"] else row["n_evals"]
            for row in rows) / len(successful) if successful else ""
        )
        strict_ert = (
            sum(row["strict_target_hit_evals"] if row["strict_success"] else row["n_evals"]
            for row in rows) / len(strict_successful) if strict_successful else ""
        )

        summaries.append({
            "method": method,
            "function": args.function,
            "dimension": args.dimension,
            "n_runs": len(rows),
            "successes": len(successful),
            "success_rate": len(successful) / len(rows),
            "ert_evals": ert,
            "mean_success_evals": (
                float(np.mean([row["target_hit_evals"] for row in successful])) if successful else ""
            ),
            "strict_successes": len(strict_successful),
            "strict_success_rate": len(strict_successful) / len(rows),
            "strict_ert_evals": strict_ert,
            "strict_mean_success_evals": (
                float(np.mean([row["strict_target_hit_evals"] for row in strict_successful])) if strict_successful else ""
            ),
            "median_final_distance": float(np.median([row["final_distance"] for row in rows])),
            "mean_seconds": float(np.mean([row["seconds"] for row in rows])),
        })

    return summaries


def evaluate(args: argparse.Namespace) -> list[dict]:
    """Evaluate PPO and the original dd-RCMA-ES across multiple runs."""
    model_path = args.model

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    config = load_model_config(model_path)
    args.population_size_scale = resolve_population_size_scale(config, args.population_size_scale)
    validate_args(args)
    if "features" not in config:
        raise ValueError("Training config with observation features is required.")

    if config.get("environment", {}).get("action_mode") != ACTION_MODE:
        raise ValueError("Saved action mode is incompatible; evaluate with the original training code.")
    if config.get("environment", {}).get("eigenvalue_feature_mode") != EIGENVALUE_FEATURE_MODE:
        raise ValueError("Saved eigenvalue features are incompatible; evaluate with the original training code.")

    if config.get("environment", {}).get("disregarded_feature_mode") != DISREGARDED_FEATURE_MODE:
        raise ValueError("Saved disregarded direction features are incompatible; evaluate with the original training code.")

    if config.get("environment", {}).get("cold_start_mode") != COLD_START_MODE:
        raise ValueError("Saved cold-start mode is incompatible; evaluate with the original training code.")

    feature_names = select_feature_names(saved_features=config["features"])
    provider_classes = list(FEATURE_PROVIDERS)
    args.action_interval_scale = config["environment"]["action_interval_scale"]
    cold_start = config.get("optimizer", {}).get("flg_covariance_cold_start", True)
    if args.disable_cold_start:
        cold_start = False

    run_dir = create_output_directory(args, model_path)
    
    evaluation_config = {
        "model_path": str(model_path),
        "training_config": config,
        "function": args.function,
        "dimension": args.dimension,
        "k_f": args.k_f,
        "condition_number": args.condition_number,
        "n_runs": args.n_runs,
        "n_diagnostic_runs": min(args.n_diagnostic_runs, args.n_runs),
        "seed": args.seed,
        "stochastic": args.stochastic,
        "max_evals": args.max_evals,
        "population_size_scale": args.population_size_scale,
        "population_size": population_size(args.dimension, args.population_size_scale),
        "target_fitness_gap": args.target_fitness_gap,
        "strict_target_fitness_gap": args.strict_target_fitness_gap,
        "cold_start": cold_start,
        "cold_start_mode": COLD_START_MODE,
        "action_interval_scale": args.action_interval_scale,
        "action_logging": "policy_decisions",
        "device": args.device,
        "workers": min(args.workers, args.n_runs),
    }

    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(evaluation_config, file, indent=2)

    run_columns = [
        "method", "function", "dimension", "seed", "success", "strict_success",
        "steps", "n_evals", "final_distance",
        "mean_k_plus", "mean_k_minus", "seconds", "target_hit_evals",
        "strict_target_hit_evals", "initial_fvalue",
    ]
    
    trajectory_columns = [
        "method", "function", "dimension", "seed",
        "iteration", "n_evals", "distance",
        "k_plus", "k_minus",
        "sigma", "beta", "cone", "cmu", "cc",
        "condition_c", "c_update_enabled",
        "action_plus", "action_minus",
        "generation_best_fitness",
    ]

    summary_columns = [
        "method", "function", "dimension", "n_runs",
        "successes", "success_rate", "ert_evals",
        "mean_success_evals", "strict_successes", "strict_success_rate",
        "strict_ert_evals", "strict_mean_success_evals",
        "median_final_distance", "mean_seconds",
    ]
    
    results = []
    diagnostic_root = run_dir / "data" / "diagnostics"
    data_dir = run_dir / "data"

    with tempfile.TemporaryDirectory(prefix="evaluation_", dir=data_dir) as temp_dir:
        temporary_dir = Path(temp_dir)

        with (data_dir / "runs.csv").open("w", newline="", encoding="utf-8") as runs_file, \
             (data_dir / "trajectories.csv").open("w", newline="", encoding="utf-8") as trajectories_file:

            runs_writer = csv.DictWriter(runs_file, fieldnames=run_columns)
            trajectories_writer = csv.DictWriter(trajectories_file, fieldnames=trajectory_columns)

            runs_writer.writeheader()
            trajectories_writer.writeheader()

            with ProcessPoolExecutor(
                max_workers=min(args.workers, args.n_runs),
                mp_context=mp.get_context("spawn"),
                initializer=_initialize_evaluation_worker,
                initargs=(str(model_path), args.device),
            ) as executor:

                batches = executor.map(
                    _evaluate_seed,
                    range(args.n_runs),
                    repeat(args),
                    repeat(feature_names),
                    repeat(provider_classes),
                    repeat(cold_start),
                    repeat(trajectory_columns),
                    repeat(temporary_dir),
                    repeat(diagnostic_root),
                )

                for ppo_result, original_result, temporary_path in tqdm(
                    batches, total=args.n_runs, desc="Evaluating", unit="run",
                ):
                    for result in (ppo_result, original_result):
                        results.append(result)
                        runs_writer.writerow(result)

                    with temporary_path.open("r", newline="", encoding="utf-8") as source:
                        shutil.copyfileobj(source, trajectories_file)

                    temporary_path.unlink()

                    runs_file.flush()
                    trajectories_file.flush()


    summaries = summarize(args, results)

    with (run_dir / "data" / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summaries)

    print(f"\nEvaluation completed: {args.function}, {args.dimension}D")

    for summary in summaries:
        print(f"{summary['method']} (absolute gap {args.target_fitness_gap:g}): "
            f"success_rate={summary['success_rate']:.2f}, "
            f"mean evals={summary['mean_success_evals']}, "
            f"ERT={summary['ert_evals']}")
        print(f"{summary['method']} (absolute gap {args.strict_target_fitness_gap:g}): "
            f"success_rate={summary['strict_success_rate']:.2f}, "
            f"mean evals={summary['strict_mean_success_evals']}, "
            f"ERT={summary['strict_ert_evals']}")

    print(f"Results saved to: {run_dir}")
    plot_and_cleanup(run_dir, keep_diagnostics=args.keep_diagnostics)
    return summaries


def plot_and_cleanup(run_dir: Path, *, keep_diagnostics: bool = False) -> None:
    """Generate plots before removing only this evaluation's raw diagnostics."""
    plot_script = Path(__file__).resolve().with_name("plot.py")
    subprocess.run(
        [sys.executable, str(plot_script), "--evaluation", str(run_dir.resolve())],
        check=True,
    )
    # A failed plot process raises above and leaves the diagnostics intact.
    diagnostic_dir = run_dir / "data" / "diagnostics"
    if not keep_diagnostics and diagnostic_dir.is_dir():
        shutil.rmtree(diagnostic_dir)
        print(f"Raw diagnostics removed: {diagnostic_dir}")


def batch_aggregate(rows, ert_key, success_key):
    """Equal weight per configuration; never drop unsuccessful cases."""
    by_case = {}
    for row in rows:
        by_case.setdefault(row["evaluation"], {})[row["method"]] = row
    ppo = [pair["ppo"] for pair in by_case.values()]
    original = [pair["original"] for pair in by_case.values()]
    def rate(group):
        return sum(row[success_key] * row["n_runs"] for row in group) / sum(row["n_runs"] for row in group)
    summary = {"ppo_success_rate": rate(ppo), "original_success_rate": rate(original)}
    if any(row[ert_key] == "" or not math.isfinite(float(row[ert_key]))
           or float(row[ert_key]) <= 0 for row in original):
        summary.update(geometric_ert_ratio=None, status="undefined_original_ert")
    elif any(row[ert_key] == "" or not math.isfinite(float(row[ert_key])) for row in ppo):
        summary.update(geometric_ert_ratio=None, status="infinite_ppo_ert")
    else:
        summary.update(geometric_ert_ratio=math.exp(math.fsum(
            math.log(float(p[ert_key])) - math.log(float(o[ert_key]))
            for p, o in zip(ppo, original)) / len(ppo)), status="finite")
    return summary


def evaluate_batch(args):
    if any(getattr(args, key) is not None for key in ("function", "dimension", "k_f", "condition_number")):
        raise ValueError("Use problem parameters in the evaluation set, not single-problem arguments.")
    set_path = args.evaluation_set
    if not set_path.is_absolute():
        set_path = PROJECT_ROOT / set_path
    cases = resolve_evaluation_set(load_yaml_mapping(set_path))
    model_path = args.model if args.model.is_absolute() else PROJECT_ROOT / args.model
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    args.population_size_scale = resolve_population_size_scale(
        load_model_config(model_path), args.population_size_scale)
    batch_name = args.run_name if args.run_name is not None else set_path.stem
    if not batch_name or Path(batch_name).name != batch_name or batch_name in (".", ".."):
        raise ValueError("Invalid batch run name.")
    batch_dir = evaluation_root(args, model_path) / batch_name
    jobs = []
    for case in cases:
        job = copy.copy(args)
        for key, value in case.items():
            setattr(job, key, value)
        job.run_name = None
        job.batch_dir = batch_dir
        if job.max_evals is None:
            job.max_evals = 10000 * job.dimension
        validate_args(job)
        jobs.append(job)
    names = [evaluation_name(job) for job in jobs]
    if len(set(names)) != len(names):
        raise ValueError("Evaluation case names collide.")
    batch_dir.mkdir(parents=True, exist_ok=False)
    snapshot = {"kind": "evaluation_batch", "model_path": str(model_path),
                "n_runs": args.n_runs, "n_diagnostic_runs": min(args.n_diagnostic_runs, args.n_runs),
                "workers": args.workers, "seed": args.seed, "device": args.device,
                "stochastic": args.stochastic,
                "keep_diagnostics": args.keep_diagnostics,
                "disable_cold_start": args.disable_cold_start,
                "population_size_scale": args.population_size_scale,
                "target_fitness_gap": args.target_fitness_gap,
                "strict_target_fitness_gap": args.strict_target_fitness_gap,
                "cases": [{**case, "evaluation": name, "max_evals": job.max_evals,
                           "population_size": population_size(job.dimension, job.population_size_scale)}
                          for case, name, job in zip(cases, names, jobs)]}
    with (batch_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(snapshot, file, indent=2)
    all_rows = []
    for index, (job, name) in enumerate(zip(jobs, names), 1):
        print(f"\nEvaluation {index}/{len(jobs)}: {name}")
        for row in evaluate(job):
            all_rows.append({"evaluation": name, "k_f": job.k_f,
                             "condition_number": job.condition_number, **row})
        # Save progress after each complete case. No aggregate for an incomplete batch.
        with (batch_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    aggregate = {"primary": batch_aggregate(all_rows, "ert_evals", "success_rate"),
                 "strict": batch_aggregate(all_rows, "strict_ert_evals", "strict_success_rate")}
    with (batch_dir / "aggregate.json").open("w", encoding="utf-8") as file:
        json.dump(aggregate, file, indent=2, allow_nan=False)
    print(f"\nBatch evaluation completed: {batch_dir}")
    for name, result in aggregate.items():
        print(f"{name}: {result}")


def main() -> None:
    args = parse_args()
    if args.evaluation_set is not None:
        evaluate_batch(args)
        return
    if args.function is None or args.dimension is None:
        raise ValueError("Specify --function and --dimension, or --evaluation-set.")
    if args.max_evals is None:
        args.max_evals = 10000 * args.dimension
    validate_args(args)
    evaluate(args)


if __name__ == "__main__":
    main()
