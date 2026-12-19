"""Compare simple complexity policies with a trained PPO model (no training).

Run from the project root. Fixed complexities are installed immediately after
cold start, not reached through a sequence of unit increases.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from evaluate import (evaluate_original, load_model_config, PROJECT_ROOT,
                      ACTION_MODE, EIGENVALUE_FEATURE_MODE,
                      DISREGARDED_FEATURE_MODE, COLD_START_MODE)
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size, resolve_population_size_scale
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.problems import Problem, resolve_problem_parameters
from ba_thesis_rl_dd_rcma_es.rl.ppo import OptimizerPPO

MODEL = None


class NullWriter:
    def writerow(self, row):
        pass


def init_worker(model_path):
    global MODEL
    torch.set_num_threads(1)
    MODEL = OptimizerPPO.load(str(model_path), device="cpu")
    MODEL.policy.set_training_mode(False)


def controlled(args, problem, xmean, sigma, seed, method, fixed=None):
    np.random.seed(seed)
    torch.manual_seed(2**32 + seed)
    env = DdRcmaEnv(
        func=problem, x_opt=problem.x_opt, xmean0=xmean.copy(), sigma0=sigma.copy(),
        feature_names=args.features, provider_classes=list(FEATURE_PROVIDERS),
        max_evals=args.max_evals, target_fitness_gap=args.strict_target_fitness_gap,
        f_opt=problem.f_opt,
        action_interval_scale=args.action_interval_scale,
        optimizer_kwargs={"flg_covariance_cold_start": args.cold_start, "lam": args.population_size},
        resample_initial_distribution=False,
    )
    targets = [problem.f_opt + args.target_fitness_gap,
               problem.f_opt + args.strict_target_fitness_gap]
    hits = [None, None]
    trace = []
    failure = ""
    complexity_sum = np.zeros(2)
    weight = 0
    last_evals = 0
    start = time.perf_counter()

    def on_iteration(info, action):
        nonlocal failure, weight, last_evals
        failure = info.get("failure_reason", "") or failure
        neval = int(info["n_evals"])
        delta = neval - last_evals
        last_evals = neval
        complexity_sum[:] += delta * np.array([info["k_plus"], info["k_minus"]])
        weight += delta
        if failure:
            return
        for i, target in enumerate(targets):
            if hits[i] is None:
                indices = np.flatnonzero(env.es.arf <= target)
                if len(indices):
                    hits[i] = int(neval - len(env.es.arf) + indices[0] + 1)

    try:
        obs, info = env.reset(seed=seed, on_iteration=on_iteration)
        done = bool(info["terminated"] or info["truncated"])
        cold_start_evals = int(info["cold_start_evals"])
        model = env.es.model
        if MODEL.observation_space.shape != env.observation_space.shape:
            raise ValueError("PPO observation space does not match environment.")
        if fixed is not None and not done:
            if fixed == "max":
                fixed = ((model.kmax + 1) // 2, model.kmax // 2)
            model.set_complexity(*fixed)
            # Only Hold follows, so no policy reads the pre-change observation.
        while not done:
            before = (int(model.klong), int(model.kshort))
            neval_before = int(env.es.neval)
            if method.startswith("ppo_"):
                action, _ = MODEL.predict(obs, deterministic=method == "ppo_deterministic")
            elif method == "always_increase":
                action = np.array([2, 2])  # categorical indices, not signed actions
            else:
                action = np.array([1, 1])  # Hold, including fixed complexity
            signed = env.actions.decode_action(action)
            obs, _, terminated, truncated, info = env.step(action, on_iteration=on_iteration)
            after = (int(model.klong), int(model.kshort))
            trace.append({"fe_before": neval_before, "k_before": before,
                          "action": signed.tolist(), "k_after": after})
            done = bool(terminated or truncated)
        n_evals = int(env.es.neval)
        return {
            "method": method, "seed": seed, "success": int(hits[0] is not None),
            "strict_success": int(hits[1] is not None), "n_evals": n_evals,
            "target_hit_evals": hits[0], "strict_target_hit_evals": hits[1],
            "mean_k_plus": complexity_sum[0] / weight if weight else None,
            "mean_k_minus": complexity_sum[1] / weight if weight else None,
            "cold_start_evals": cold_start_evals, "decisions": len(trace),
            "failure_reason": failure, "seconds": time.perf_counter() - start,
            "actions": trace,
        }
    finally:
        env.close()


def evaluate_seed(job):
    args, seed = job
    np.random.seed(seed)
    problem = Problem(id_func=args.function, dim=args.dimension, seed=seed,
                      k_f=args.k_f, condition_number=args.condition_number)
    xmean, sigma = problem.get_initial_distribution()
    original = evaluate_original(args, problem, xmean, sigma, args.cold_start,
                                 seed, NullWriter())
    original.update(cold_start_evals=None, decisions=None, failure_reason="", actions=[])
    rows = [original]
    kmax = min(args.population_size, args.dimension - 1)
    for method, fixed in [("always_hold", None), ("always_increase", None),
                          ("fixed_2_1", (2, 1)), ("fixed_4_1", (4, 1)),
                          ("fixed_6_1", (6, 1)), ("fixed_8_1", (8, 1)),
                          ("fixed_1_4", (1, 4)), ("fixed_1_8", (1, 8)),
                          ("fixed_4_2", (4, 2)), ("fixed_2_2", (2, 2)),
                          ("fixed_4_4", (4, 4)), ("fixed_8_8", (8, 8)),
                          ("fixed_max", "max"),
                          ("fixed_max_reverse", (kmax // 2, (kmax + 1) // 2)),
                          ("ppo_deterministic", None),
                          ("ppo_stochastic", None)]:
        if isinstance(fixed, tuple) and sum(fixed) > kmax:
            continue
        rows.append(controlled(args, problem, xmean, sigma, seed, method, fixed))
    return rows


def ert(rows, strict=False):
    success_key = "strict_success" if strict else "success"
    hit_key = "strict_target_hit_evals" if strict else "target_hit_evals"
    n_success = sum(row[success_key] for row in rows)
    return (sum(row[hit_key] if row[success_key] else row["n_evals"] for row in rows)
            / n_success if n_success else math.inf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("evaluations/complexity_diagnostic"))
    parser.add_argument("--function", default="rotated_cigar_discus")
    parser.add_argument("--dimension", type=int, default=80)
    parser.add_argument("--k-f", type=int, default=1)
    parser.add_argument("--condition-number", type=float, default=1e6)
    parser.add_argument("--n-runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--population-size-scale", type=float, default=None,
                        help="Population scale for all methods (default: saved training scale).")
    args = parser.parse_args()
    if args.n_runs < 1 or args.workers < 1 or args.dimension < 20:
        parser.error("Use positive run/worker counts and dimension >= 20 (fixed rank 4+4).")
    args.model = args.model.resolve()
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    config = load_model_config(args.model)
    settings = config["environment"]
    for key, expected in {"action_mode": ACTION_MODE,
                          "eigenvalue_feature_mode": EIGENVALUE_FEATURE_MODE,
                          "disregarded_feature_mode": DISREGARDED_FEATURE_MODE,
                          "cold_start_mode": COLD_START_MODE}.items():
        if settings.get(key) != expected:
            raise ValueError(f"Saved model has incompatible {key}: {settings.get(key)!r}")
    args.features = select_feature_names(saved_features=config["features"])
    args.action_interval_scale = float(settings["action_interval_scale"])
    args.cold_start = config.get("optimizer", {}).get("flg_covariance_cold_start", True)
    if not args.cold_start:
        raise ValueError("This diagnostic expects the original cold start to be enabled.")
    args.max_evals = 10000 * args.dimension
    args.population_size_scale = resolve_population_size_scale(config, args.population_size_scale)
    args.population_size = population_size(args.dimension, args.population_size_scale)
    if args.max_evals < args.population_size:
        raise ValueError("max_evals must allow at least one generation.")
    args.target_fitness_gap = 1e-8
    args.strict_target_fitness_gap = 1e-12
    args.k_f, args.condition_number = resolve_problem_parameters(
        args.function, args.dimension, args.k_f, args.condition_number)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with (out / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"{args.function} | n={args.dimension} | k_f={args.k_f} | "
          f"condition={args.condition_number:g} | wait={args.action_interval_scale:g}", flush=True)
    print(f"Model: {args.model}\nSeeds: {args.seed}..{args.seed + args.n_runs - 1}", flush=True)
    rows = []
    jobs = [(args, seed) for seed in range(args.seed, args.seed + args.n_runs)]
    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        with ProcessPoolExecutor(max_workers=min(args.workers, args.n_runs),
                                 mp_context=mp.get_context("spawn"),
                                 initializer=init_worker, initargs=(args.model,)) as pool:
            for batch in tqdm(pool.map(evaluate_seed, jobs), total=len(jobs), unit="seed"):
                for row in batch:
                    rows.append(row)
                    f.write(json.dumps(row, default=float) + "\n")
                f.flush()
    groups = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)
    original_ert = ert(groups["original"], strict=True)
    summary = []
    for method, group in groups.items():
        primary, strict = ert(group), ert(group, strict=True)
        actions = [entry["action"] for row in group for entry in row["actions"]]
        mean_k = [float(np.mean([r[key] for r in group if r[key] not in (None, "")]))
                  for key in ("mean_k_plus", "mean_k_minus")]
        summary.append({"method": method, "successes_1e-8": sum(r["success"] for r in group),
                        "successes_1e-12": sum(r["strict_success"] for r in group),
                        "ert_1e-8": primary, "ert_1e-12": strict,
                        "strict_ert_ratio": strict / original_ert if math.isfinite(original_ert) and original_ert > 0 else None,
                        "mean_k_plus": mean_k[0], "mean_k_minus": mean_k[1],
                        "decisions": len(actions),
                        "both_increase_pct": 100 * sum(a == [1, 1] for a in actions) / len(actions) if actions else None,
                        "numerical_failures": sum(bool(r["failure_reason"]) for r in group)})
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("\nPolicy                 Success (strict)    ERT 1e-8    ERT 1e-12    Ratio 1e-12")
    for s in summary:
        ratio = s["strict_ert_ratio"]
        print(f"{s['method']:22} {s['successes_1e-12']:3}/{args.n_runs:<3} "
              f"{s['ert_1e-8']:17.1f} {s['ert_1e-12']:12.1f} "
              f"{ratio if ratio is not None else float('nan'):13.4f}")
    inc_by_seed = {r["seed"]: r for r in groups["always_increase"]}
    det = groups["ppo_deterministic"]
    same_trace = sum(r["actions"] == inc_by_seed[r["seed"]]["actions"] for r in det)
    same_hits = sum((r["target_hit_evals"], r["strict_target_hit_evals"], r["n_evals"]) ==
                    tuple(inc_by_seed[r["seed"]][key] for key in
                          ("target_hit_evals", "strict_target_hit_evals", "n_evals")) for r in det)
    det_summary = next(s for s in summary if s["method"] == "ppo_deterministic")
    print(f"\nPPO deterministic: {det_summary['both_increase_pct']}% joint (+1,+1) actions")
    print(f"Exact decision trace match vs Always Increase: {same_trace}/{args.n_runs}")
    print(f"Exact FE/target-hit match vs Always Increase: {same_hits}/{args.n_runs}")
    print(f"Saved: {out / 'summary.csv'} and {out / 'runs.jsonl'}")


if __name__ == "__main__":
    main()
