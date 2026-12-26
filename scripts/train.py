import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


import argparse
import json
import signal
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from ba_thesis_rl_dd_rcma_es.actions import ACTION_MODE
from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size, resolve_population_size_scale
from ba_thesis_rl_dd_rcma_es.config import (
    parse_config_args, load_yaml_mapping, RUN_CONFIG_VERSION, require_current_run_config,
)
from ba_thesis_rl_dd_rcma_es.problem_sets import resolve_training_set, resolve_validation_set, sample_training_problem
from ba_thesis_rl_dd_rcma_es.features.eigenvalues import EIGENVALUE_FEATURE_MODE
from ba_thesis_rl_dd_rcma_es.features.disregarded import DISREGARDED_FEATURE_MODE
from ba_thesis_rl_dd_rcma_es.problems import (
    Problem, PROBLEM_IDS, resolve_problem_parameters, structural_complexity_target,
)
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import COLD_START_MODE, DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, FEATURE_GROUPS, OPTIONAL_GROUPS, select_feature_names
from ba_thesis_rl_dd_rcma_es.rl.ppo import OptimizerPPO
from ba_thesis_rl_dd_rcma_es.rl.training_logger import TrainingLogger
from ba_thesis_rl_dd_rcma_es.rl.validation import validation_case_label
from ba_thesis_rl_dd_rcma_es.rl.validation import ValidationTracker, plot_validation
from ba_thesis_rl_dd_rcma_es.rl.checkpoint import load_checkpoint, rollback_logs, save_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PPO model for dd-RCMA-ES.")

    # experiment args
    parser.add_argument("--function", choices=sorted(PROBLEM_IDS), default=None)
    parser.add_argument("--dimension", type=int, default=None)
    parser.add_argument("--training-set", type=Path, default=None,
                        help="YAML problem set sampled per episode.")
    parser.add_argument("--validation-set", type=Path, default=None,
                        help="YAML grid of fixed validation configurations.")
    parser.add_argument("--validation-runs-per-problem", type=int, default=20)
    parser.add_argument("--validation-seed", type=int, default=10000)
    parser.add_argument("--k-f", type=int, default=None, help="Number of special directions (per side for Cigar-Discus and Ellipsoid Cigar-Discus; also low_rank_quartic; default: floor(ln(n))).")
    parser.add_argument("--condition-number", type=float, default=None, help="Condition number (rotated Cigar/Discus: default 1e6; rotated Cigar-Discus: 1e8; Ellipsoid Cigar-Discus: 1e4 before diagonal scaling).")
    parser.add_argument("--seed", type=int, default=2**32 - 1)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default="runs")

    # environment args
    parser.add_argument("--max-evals", type=int, default=None)
    fitness_target = parser.add_mutually_exclusive_group()
    fitness_target.add_argument("--target-fitness-gap", type=float, default=None,
                                help="Absolute fitness gap (default: 1e-12).")
    fitness_target.add_argument("--target-fitness-ratio", type=float, default=None,
                                help="Legacy relative fitness target (explicit opt-in).")
    parser.add_argument("--action-interval-scale", type=float, default=0.02, 
                        help="Scale of the covariance adaptation waiting time; 0 disables intervals.")
    parser.add_argument("--disable-cold-start", action="store_true")
    parser.add_argument("--population-size-scale", type=float, default=None,
                        help="Scale the original optimizer population size (default: 1.0).")
    parser.add_argument("--alpha-k", type=float, default=None,
                        help="Weight of the training-only terminal complexity bonus (default: 0).")

    # training args
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--optimizer-iterations", type=int, default=None,
                        help="Training budget in optimizer iterations across all environments.")
    budget.add_argument("--timesteps", type=int, default=None,
                        help="Legacy training budget in RL decision steps (default: 8192 if neither is set).")
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--validation-count", type=int, default=None,
                        help="Validation milestones in this training segment (default: 20 for new runs, saved count on resume).")

    # resume args
    parser.add_argument("--resume", type=Path, default=None)
    additional = parser.add_mutually_exclusive_group()
    additional.add_argument("--additional-optimizer-iterations", type=int, default=None)
    additional.add_argument("--additional-timesteps", type=int, default=None)

    # PPO args
    parser.add_argument("--expert-loss-coef", type=float, default=None,
                        help="Weight of the original-action cross-entropy loss (default: 0).")
    parser.add_argument("--net-arch", nargs="+", type=int, default=None,
                        help="Hidden widths for actor and critic (default: 64 64).")
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=1.0)

    for group in FEATURE_GROUPS:
        parser.add_argument(f"--feature-{group.replace('_', '-')}",
                            action=argparse.BooleanOptionalAction, default=None,
                            help=f"Enable/disable {group} observation features "
                                 f"(default: {'disabled' if group in OPTIONAL_GROUPS else 'enabled'}).")

    args = parse_config_args(
        parser,
        sections={
            "features": {group: f"feature_{group}" for group in FEATURE_GROUPS},
            "ppo": {name: name for name in (
                "net_arch", "n_steps", "batch_size", "n_epochs", "learning_rate",
                "clip_range", "gamma", "gae_lambda", "expert_loss_coef",
            )},
            "validation": {"count": "validation_count",
                           "runs_per_problem": "validation_runs_per_problem",
                           "seed": "validation_seed"},
        },
        exclusive_groups=(
            ("target_fitness_gap", "target_fitness_ratio"),
            ("optimizer_iterations", "timesteps"),
            ("additional_optimizer_iterations", "additional_timesteps"),
        ),
    )
    if args.config is not None and args.resume is not None:
        parser.error("Resume uses the saved run config; omit --config when resuming.")
    if args.resume is not None and args.net_arch is not None:
        parser.error("Resume uses the saved architecture; omit --net-arch.")
    if args.resume is None and args.net_arch is None:
        args.net_arch = [64, 64]
    if args.resume is None and args.population_size_scale is None:
        args.population_size_scale = 1.0
    if args.resume is None and args.alpha_k is None:
        args.alpha_k = 0.0
    if args.resume is None and args.expert_loss_coef is None:
        args.expert_loss_coef = 0.0
    if args.resume is None and args.validation_count is None:
        args.validation_count = 20
    if args.target_fitness_gap is None and args.target_fitness_ratio is None:
        args.target_fitness_gap = 1e-12
    if args.target_fitness_ratio is None:
        args.target_fitness_ratio = 1e-12
    return args


def validate_args(args: argparse.Namespace) -> None:
    if not args.net_arch or any(type(n) is not int or n < 1 for n in args.net_arch):
        raise ValueError("net_arch must contain positive integer widths.")
    if args.dimension < 3:
        raise ValueError("Dimension must be at least 3 for two retained directions.")
    args.population_size = population_size(args.dimension, args.population_size_scale)
    if args.gamma != 1.0:
        raise ValueError("Terminal reward requires gamma=1 to preserve the episode objective.")
    args.k_f, args.condition_number = resolve_problem_parameters(args.function, args.dimension, args.k_f, args.condition_number)
    if getattr(args, "training_problems", None) is not None:
        args.training_problems = resolve_training_set(args.training_problems, args.dimension)
    if args.validation_problems is not None:
        args.validation_problems = resolve_validation_set(args.validation_problems, args.dimension)
    if not np.isfinite(args.alpha_k) or args.alpha_k < 0:
        raise ValueError("alpha_k must be finite and non-negative.")
    if not np.isfinite(args.expert_loss_coef) or args.expert_loss_coef < 0:
        raise ValueError("expert_loss_coef must be finite and non-negative.")
    if args.alpha_k > 0:
        # Check every training configuration before launching worker processes.
        # Use the actual population-dependent dd-RCMA-ES rank bound.
        k_max = min(args.population_size, args.dimension - 1)
        if args.training_problems is None:
            structural_complexity_target(args.function, args.k_f, args.condition_number, k_max)
        else:
            for group in args.training_problems["problems"]:
                for k in group["k_f"]:
                    for condition in group["condition_number"]:
                        k_f, condition_number = resolve_problem_parameters(
                            group["function"], args.dimension, k, condition)
                        structural_complexity_target(group["function"], k_f, condition_number, k_max)
    if args.validation_runs_per_problem < 1:
        raise ValueError("validation_runs_per_problem must be positive.")
    if not 0 <= args.validation_seed or args.validation_seed + args.validation_runs_per_problem > 2**32:
        raise ValueError("Invalid validation seed range.")
    if args.n_envs < 1:
        raise ValueError("n_envs must be positive.")
    if not args.n_envs - 1 <= args.seed < 2**32:
        raise ValueError("Invalid training seed range.")
    if args.optimizer_iterations is not None:
        if args.optimizer_iterations < 1 or args.timesteps is not None:
            raise ValueError("Require a positive optimizer iteration budget only.")
    elif args.timesteps is None or args.timesteps < 1:
        raise ValueError("Timesteps must be positive.")
    if args.max_evals < args.population_size:
        raise ValueError("max_evals must allow at least one generation.")
    if args.target_fitness_gap is not None and (not np.isfinite(args.target_fitness_gap) or args.target_fitness_gap <= 0):
        raise ValueError("target_fitness_gap must be finite and positive.")
    if not np.isfinite(args.target_fitness_ratio) or not 0 < args.target_fitness_ratio < 1:
        raise ValueError("target_fitness_ratio must be between 0 and 1.")
    if not np.isfinite(args.action_interval_scale) or args.action_interval_scale < 0:
        raise ValueError("action_interval_scale must be finite and non-negative.")
    if args.n_steps < 2:
        raise ValueError("n_steps must be at least 2.")
    if args.batch_size < 2 or args.n_epochs < 1:
        raise ValueError("Invalid PPO batch size or epoch count.")
    if args.learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if not 0 <= args.gae_lambda <= 1:
        raise ValueError("gae_lambda must be between 0 and 1.")
    if args.validation_count < 0:
        raise ValueError("validation_count must be non-negative.")

    buffer_size = args.n_steps * args.n_envs
    if buffer_size % args.batch_size != 0:
        raise ValueError("n_steps * n_envs must be divisible by batch_size.")

    if args.run_name is not None and (
        not args.run_name
        or Path(args.run_name).name != args.run_name
        or args.run_name in (".", "..")
    ):
        raise ValueError("Invalid run name.")


def get_feature_config(args=None, saved_features=None) -> tuple[list[str], list[type]]:
    disabled = [group for group in FEATURE_GROUPS
                if getattr(args, f"feature_{group}", None) is False]
    enabled = [group for group in OPTIONAL_GROUPS
               if getattr(args, f"feature_{group}", None) is True]
    return select_feature_names(disabled, saved_features, enabled_groups=enabled), list(FEATURE_PROVIDERS)


def create_run_directory(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir)

    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    run_name = args.run_name

    if run_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        label = "mixed" if args.training_problems is not None else args.function
        run_name = f"{label}_{args.dimension}d_seed{args.seed}_{timestamp}"

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    return run_dir


def save_config(args: argparse.Namespace, feature_names: list[str], run_dir: Path) -> None:
    config = {
        "schema_version": RUN_CONFIG_VERSION,
        "experiment": {
            "function": args.function,
            "dimension": args.dimension,
            "k_f": args.k_f,
            "condition_number": args.condition_number,
            "seed": args.seed,
        },
        "environment": {
            "max_evals": args.max_evals,
            "target_fitness_gap": args.target_fitness_gap,
            "target_fitness_ratio": args.target_fitness_ratio,
            "action_interval_scale": args.action_interval_scale,
            "alpha_k": args.alpha_k,
            "action_mode": ACTION_MODE,
            "eigenvalue_feature_mode": EIGENVALUE_FEATURE_MODE,
            "disregarded_feature_mode": DISREGARDED_FEATURE_MODE,
            "cold_start_mode": COLD_START_MODE,
        },
        "optimizer": {
            "population_size_scale": args.population_size_scale,
            "population_size": args.population_size,
            "flg_covariance_cold_start": not args.disable_cold_start,
        },
        "training": {
            "timesteps": args.timesteps,
            "optimizer_iterations": args.optimizer_iterations,
            "n_envs": args.n_envs,
            "device": args.device,
            "validation_count": args.validation_count,
            "validation_runs_per_problem": args.validation_runs_per_problem,
            "validation_seed": args.validation_seed,
        },
        "ppo": {
            "policy": "MlpPolicy",
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "n_epochs": args.n_epochs,
            "learning_rate": args.learning_rate,
            "clip_range": args.clip_range,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "expert_loss_coef": args.expert_loss_coef,
            "net_arch": args.net_arch,
            "activation_fn": "tanh",
        },
        "features": feature_names,
    }

    if args.training_problems is not None:
        config["experiment"]["training_set"] = args.training_problems

    if args.validation_problems is not None:
        config["experiment"]["validation_set"] = args.validation_problems
        if args.validation_set is not None:
            config["experiment"]["validation_set_source"] = str(args.validation_set)

    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)


def load_resume_config(args: argparse.Namespace, run_dir: Path) -> dict:
    with (run_dir / "config.json").open(encoding="utf-8") as file:
        config = require_current_run_config(json.load(file))

    experiment = config["experiment"]
    environment = config["environment"]
    if environment.get("action_mode") != ACTION_MODE:
        raise ValueError("Saved action mode is incompatible; start a new training run.")
    if environment.get("eigenvalue_feature_mode") != EIGENVALUE_FEATURE_MODE:
        raise ValueError("Saved eigenvalue features are incompatible; start a new training run.")
    if environment.get("disregarded_feature_mode") != DISREGARDED_FEATURE_MODE:
        raise ValueError("Saved disregarded direction features are incompatible; start a new training run.")
    if environment.get("cold_start_mode") != COLD_START_MODE:
        raise ValueError("Saved cold-start mode is incompatible; start a new training run.")
    training = config["training"]
    ppo = config["ppo"]

    args.training_problems = experiment.get("training_set")
    args.validation_problems = experiment.get("validation_set")
    args.function = experiment["function"]
    args.dimension = experiment["dimension"]
    args.seed = experiment["seed"]
    saved_k_f, saved_condition_number = resolve_problem_parameters(
        args.function, args.dimension, experiment.get("k_f"), experiment.get("condition_number"),
    )
    if args.k_f is not None and args.k_f != saved_k_f:
        raise ValueError("Cannot change k_f when resuming a training run.")
    if args.condition_number is not None and args.condition_number != saved_condition_number:
        raise ValueError("Cannot change condition_number when resuming a training run.")
    args.k_f, args.condition_number = saved_k_f, saved_condition_number

    args.max_evals = environment["max_evals"]
    args.target_fitness_gap = environment["target_fitness_gap"]
    args.target_fitness_ratio = environment.get("target_fitness_ratio", 1e-10)
    args.action_interval_scale = environment["action_interval_scale"]
    saved_alpha_k = environment.get("alpha_k", 0.0)
    if args.alpha_k is not None and args.alpha_k != saved_alpha_k:
        raise ValueError("Cannot change alpha_k when resuming a training run.")
    args.alpha_k = saved_alpha_k
    saved_scale = resolve_population_size_scale(config)
    if args.population_size_scale is not None and args.population_size_scale != saved_scale:
        raise ValueError("Cannot change population_size_scale when resuming a training run.")
    args.population_size_scale = saved_scale
    args.disable_cold_start = not config["optimizer"]["flg_covariance_cold_start"]

    args.n_envs = training["n_envs"]
    if args.validation_count is None:
        args.validation_count = training.get("validation_count", 20)
    args.validation_runs_per_problem = training.get("validation_runs_per_problem", 20)
    args.validation_seed = training.get("validation_seed", 10000)
    args.validation_total_timesteps = training.get("timesteps")
    args.validation_total_optimizer_iterations = training.get("optimizer_iterations")
    args.net_arch = ppo.get("net_arch", [64, 64])
    args.n_steps = ppo["n_steps"]
    args.batch_size = ppo["batch_size"]
    args.n_epochs = ppo["n_epochs"]
    args.learning_rate = ppo["learning_rate"]
    args.clip_range = ppo["clip_range"]
    args.gamma = ppo["gamma"]
    args.gae_lambda = ppo["gae_lambda"]
    saved_expert_coef = ppo.get("expert_loss_coef", 0.0)
    if args.expert_loss_coef is not None and args.expert_loss_coef != saved_expert_coef:
        raise ValueError("Cannot change expert_loss_coef when resuming a training run.")
    args.expert_loss_coef = saved_expert_coef

    if args.validation_total_optimizer_iterations is not None:
        if args.additional_optimizer_iterations is None:
            raise ValueError("This run requires --additional-optimizer-iterations.")
        args.optimizer_iterations = args.additional_optimizer_iterations
        args.timesteps = None
    else:
        if args.additional_timesteps is None:
            raise ValueError("Legacy run requires --additional-timesteps.")
        args.timesteps = args.additional_timesteps
        args.optimizer_iterations = None

    # Use the additional budget for this segment, not the original budget.
    args.validation_total_timesteps = args.timesteps
    args.validation_total_optimizer_iterations = args.optimizer_iterations
    source = experiment.get("validation_set_source")
    args.validation_set = Path(source) if source else None
    return config


def make_env(args: argparse.Namespace, feature_names: list[str], provider_classes: list[type],
    session_dir: Path, env_index: int, next_episode_indices: list[int]):
    def initialize():
        # Each environment owns its seed counter, including in subprocesses.
        episode_index = next_episode_indices[env_index]

        if args.n_envs > 1:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            torch.set_num_threads(1)

        def create_problem():
            nonlocal episode_index

            episode_seed = (args.seed - episode_index * args.n_envs - env_index)

            if not 0 <= episode_seed < 2**32:
                raise ValueError("Training episode seed range exhausted.")

            if args.training_problems is None:
                parameters = {"function": args.function, "k_f": args.k_f,
                              "condition_number": args.condition_number}
            else:
                parameters = sample_training_problem(args.training_problems, episode_seed)
            problem = Problem(id_func=parameters["function"], dim=args.dimension, seed=episode_seed,
                              k_f=parameters["k_f"], condition_number=parameters["condition_number"])
            if args.training_problems is not None:
                problem.training_metadata = {**parameters, "problem_seed": episode_seed}

            if args.n_envs > 1:
                # The optimizer uses NumPy's process-local global RNG.
                np.random.seed(episode_seed)

            episode_index += 1
            return problem

        initial_problem = create_problem()
        xmean0, sigma0 = initial_problem.get_initial_distribution()

        first_reset = True

        def problem_factory():
            nonlocal first_reset

            if first_reset:
                first_reset = False
                return initial_problem

            problem = create_problem()
            env.next_episode_index = episode_index
            return problem

        env = DdRcmaEnv(
            func=initial_problem,
            x_opt=initial_problem.x_opt,
            xmean0=xmean0,
            sigma0=sigma0,
            feature_names=feature_names,
            provider_classes=provider_classes,
            max_evals=args.max_evals,
            target_fitness_gap=args.target_fitness_gap,
            target_fitness_ratio=args.target_fitness_ratio,
            f_opt=initial_problem.f_opt,
            action_interval_scale=args.action_interval_scale,
            alpha_k=args.alpha_k,
            expert_guidance=args.expert_loss_coef > 0,
            optimizer_kwargs={
                "lam": args.population_size,
                "flg_covariance_cold_start": not args.disable_cold_start,
            },
            resample_initial_distribution=False,
            problem_factory=problem_factory,
        )

        env.next_episode_index = episode_index

        return Monitor(
            env,
            filename=str(session_dir / f"monitor_env_{env_index}.csv"),
            info_keywords=(
                "n_evals",
                "iteration",
                "distance",
                "k_plus",
                "k_minus",
            ),
        )

    return initialize


def create_training_env(args: argparse.Namespace, feature_names: list[str],
                        provider_classes: list[type], session_dir: Path,
                        next_episode_indices: list[int]):
    env_fns = [
        make_env(
            args=args,
            feature_names=feature_names,
            provider_classes=provider_classes,
            session_dir=session_dir,
            env_index=i,
            next_episode_indices=next_episode_indices,
        )
        for i in range(args.n_envs)
    ]

    if args.n_envs > 1:
        # Set native library thread limits before starting fresh Python processes.
        thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                       "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
        previous = {name: os.environ.get(name) for name in thread_vars}
        try:
            for name in thread_vars:
                os.environ[name] = "1"
            return SubprocVecEnv(env_fns, start_method="spawn")
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    return DummyVecEnv(env_fns)


def create_model(args: argparse.Namespace, env):
    policy_kwargs = {"net_arch": args.net_arch, "activation_fn": nn.Tanh}

    return OptimizerPPO(
        policy="MlpPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        learning_rate=args.learning_rate,
        clip_range=args.clip_range,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        expert_loss_coef=args.expert_loss_coef,
        seed=args.seed,
        device=args.device,
        verbose=1,
    )


class ProgressCallback(BaseCallback):
    def __init__(self, progress, start_step, iteration_budget=False):
        super().__init__()
        self.progress = progress
        self.last_step = start_step
        self.iteration_budget = iteration_budget

    def _on_step(self) -> bool:
        current = self.model.optimizer_iterations if self.iteration_budget else self.num_timesteps
        if self.iteration_budget:
            self.progress.set_postfix_str(f"RL steps: {self.num_timesteps:,}", refresh=False)
            self.progress.update(current - self.last_step)
        else:
            self.progress.update(min(current - self.last_step, self.progress.total - self.progress.n))
        self.last_step = current
        return True


def train(args: argparse.Namespace, run_dir: Path, feature_names: list[str],
          provider_classes: list[type], checkpoint: dict | None = None) -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session_dir = run_dir / "sessions" / timestamp
    session_dir.mkdir(parents=True, exist_ok=False)

    # Record the actual execution backend.
    with (session_dir / "execution.json").open("w", encoding="utf-8") as file:
        json.dump({"n_envs": args.n_envs}, file, indent=4)

    if checkpoint is None:
        next_episode_indices = [0] * args.n_envs
    else:
        saved_indices = checkpoint.get("next_episode_indices")

        if (
            not isinstance(saved_indices, list)
            or len(saved_indices) != args.n_envs
            or any(not isinstance(i, int) or i < 0 for i in saved_indices)
        ):
            raise ValueError("Checkpoint has no valid episode seed state.")

        next_episode_indices = saved_indices.copy()

    env = create_training_env(args, feature_names, provider_classes, session_dir, next_episode_indices)
    training_logger = TrainingLogger(
        run_dir=run_dir, feature_names=feature_names, resume_state=checkpoint["logger"] if checkpoint else None,
        log_problem=args.training_problems is not None,
        log_complexity_reward=args.alpha_k > 0,
    )

    try:
        if checkpoint is None:
            model = create_model(args, env)
        else:
            model_path = run_dir / checkpoint["model"]
            model = OptimizerPPO.load(str(model_path), env=env, device=args.device)
            model._last_obs = None
            if model.expert_loss_coef != args.expert_loss_coef:
                raise ValueError("Model expert_loss_coef does not match the run config.")

            if model.num_timesteps != checkpoint["num_timesteps"]:
                raise ValueError("Model timesteps do not match checkpoint metadata.")

        iteration_budget = args.optimizer_iterations is not None
        if not hasattr(model, "optimizer_iterations"):
            # Legacy one-iteration checkpoints have an exact decision/iteration mapping.
            model.optimizer_iterations = (
                model.num_timesteps if args.action_interval_scale == 0 or model.num_timesteps == 0 else None
            )
        if iteration_budget and model.optimizer_iterations is None:
            raise ValueError("Checkpoint has no cumulative optimizer iteration count.")
        if checkpoint is not None and checkpoint.get("optimizer_iterations") is not None:
            if model.optimizer_iterations != checkpoint["optimizer_iterations"]:
                raise ValueError("Model optimizer iterations do not match checkpoint metadata.")

        # sb3 metrics
        logger = configure(str(session_dir / "sb3"), ["csv"])
        model.set_logger(logger)

        if args.training_problems is None:
            print(f"\nRun: {run_dir.name} | {args.function} {args.dimension}D")
        else:
            print(f"\nRun: {run_dir.name} | mixed training set {args.dimension}D")
        print(f"Hidden layers: {' x '.join(map(str, args.net_arch))} | alpha_k: {args.alpha_k:g}")
        print(f"Population: {args.population_size} (scale {args.population_size_scale:g}) | "
              f"k_max: {min(args.population_size, args.dimension - 1)}")
        if args.expert_loss_coef > 0:
            print(f"Original-action loss coefficient: {args.expert_loss_coef:g}")
        if args.validation_count > 0:
            if args.validation_problems is not None:
                name = args.validation_set.stem if args.validation_set is not None else "saved validation set"
                print(f"Validation: {name} | starting seed {args.validation_seed} | "
                      f"{args.validation_runs_per_problem} runs each")
                for case_id, case in enumerate(args.validation_problems["problems"]):
                    parameters = [f"dim {args.validation_problems['dimension']}"]
                    if case["condition_number"] is not None:
                        mantissa, exponent = f"{case['condition_number']:.12e}".split("e")
                        parameters.append(f"condition_number {mantissa.rstrip('0').rstrip('.')}e{int(exponent):+d}")
                    if case["k_f"] is not None:
                        parameters.append(f"k_f {case['k_f']}")
                    suffix = f" ({', '.join(parameters)})" if parameters else ""
                    print(f"  {validation_case_label(case_id)} {case['function']}{suffix}")
            else:
                print(f"Validation: {args.function} | starting seed {args.validation_seed} | "
                      f"{args.validation_runs_per_problem} runs")
        validator = ValidationTracker(args, run_dir, feature_names, provider_classes, checkpoint)

        if checkpoint is not None:
            validator.maybe_validate(model)

        
        rollout_size = args.n_steps * args.n_envs
        budget = args.optimizer_iterations if iteration_budget else args.timesteps
        start = model.optimizer_iterations if iteration_budget else model.num_timesteps
        target = start + budget

        def completed():
            return model.optimizer_iterations if iteration_budget else model.num_timesteps

        try:
            with tqdm(total=budget, desc="Training", unit="iter" if iteration_budget else "steps", dynamic_ncols=True) as progress:
                callbacks = CallbackList([training_logger, ProgressCallback(progress, start, iteration_budget)])

                while completed() < target:
                    next_validation = validator.next_target()
                    if iteration_budget:
                        # Finish a full PPO rollout before checking the optimizer budget.
                        steps = rollout_size
                    else:
                        steps = target - completed()
                        if next_validation is not None:
                            steps = min(steps, max(rollout_size, next_validation - model.num_timesteps))

                    model.learn(total_timesteps=steps, callback=callbacks, reset_num_timesteps=False)
                    if (not iteration_budget or completed() >= target
                            or (next_validation is not None and completed() >= next_validation)):
                        next_episode_indices = env.get_attr("next_episode_index")
                        save_checkpoint(model, run_dir, training_logger, next_episode_indices,
                                        iteration_budget=iteration_budget)
                        validator.maybe_validate(model)

            if iteration_budget:
                print(f"Optimizer iterations: {model.optimizer_iterations:,} | RL steps: {model.num_timesteps:,}"
                      f" | Function evaluations: {model.optimizer_evals:,}")

            final_path = run_dir / "model_final"
            model.save(str(final_path))
            
            if (run_dir / "validation.csv").exists():
                plot_validation(run_dir)

            print(f"\nTraining completed: {final_path}.zip")

        except KeyboardInterrupt:
            print("\nTraining interrupted. Resume from the last checkpoint.")
            raise SystemExit(130)

    finally:
        training_logger.close()
        env.close()


def main() -> None:
    args = parse_args()

    if args.resume is not None:
        if any(getattr(args, f"feature_{group}") is not None for group in FEATURE_GROUPS):
            raise ValueError("Resume uses the saved observation features; omit feature switches.")
        if args.training_set is not None or args.validation_set is not None:
            raise ValueError("Resume uses the saved problem sets; omit --training-set and --validation-set.")
        if args.additional_timesteps is None and args.additional_optimizer_iterations is None:
            raise ValueError("--resume requires an additional budget in the original budget unit.")
        if args.timesteps is not None or args.optimizer_iterations is not None:
            raise ValueError("Use an --additional-* budget with --resume.")

        run_dir = args.resume
        if not run_dir.is_absolute():
            run_dir = PROJECT_ROOT / run_dir

        checkpoint = load_checkpoint(run_dir)
        config = load_resume_config(args, run_dir)
        validate_args(args)

        feature_names, provider_classes = get_feature_config(saved_features=config["features"])

        rollback_logs(run_dir, checkpoint["logger"])

    else:
        
        args.training_problems = None
        args.validation_problems = None
        if args.training_set is not None:
            path = args.training_set
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            args.training_problems = resolve_training_set(load_yaml_mapping(path), args.dimension)
            args.dimension = args.training_problems["dimension"]
        if args.validation_set is not None:
            path = args.validation_set
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            grid = load_yaml_mapping(path)
            if args.dimension is None:
                args.dimension = grid.get("dimension")
            args.validation_problems = resolve_validation_set(grid, args.dimension)
            if args.function is None and args.training_problems is not None:
                if args.k_f is not None or args.condition_number is not None:
                    raise ValueError("Specify k_f and condition_number in the problem sets for mixed training.")
                # Retain a concrete reference in legacy experiment metadata.
                reference = args.validation_problems["problems"][0]
                args.function, args.k_f, args.condition_number = (
                    reference["function"], reference["k_f"], reference["condition_number"])
        if args.function is None or args.dimension is None:
            raise ValueError("--function (validation reference) and --dimension are required for new training.")
    
        if args.max_evals is None:
            args.max_evals = 10000 * args.dimension
        
        if args.additional_timesteps is not None or args.additional_optimizer_iterations is not None:
            raise ValueError("Additional budget requires --resume.")

        if args.timesteps is None and args.optimizer_iterations is None:
            args.timesteps = 8192
        args.validation_total_timesteps = args.timesteps
        args.validation_total_optimizer_iterations = args.optimizer_iterations

        validate_args(args)
        feature_names, provider_classes = get_feature_config(args)
        run_dir = create_run_directory(args)
        save_config(args, feature_names, run_dir)
        checkpoint = None

    train(args, run_dir, feature_names, provider_classes, checkpoint)


if __name__ == "__main__":
    main()
