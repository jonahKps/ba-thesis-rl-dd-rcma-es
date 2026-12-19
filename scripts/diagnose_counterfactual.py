"""Paired local complexity interventions at actual PPO decision states.

Only one side changes; the other is held fixed. Each branch starts from a deep
copy of the same environment, uses common initial NumPy RNG state and holds its
chosen rank over equal pre-action waiting-time horizons. Optional continuation
uses Hold or deterministic PPO. No training or checkpoint modification.
"""
import argparse
import copy
import csv
import json
import math
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size, resolve_population_size_scale

MODEL = None


def ranks(env):
    return int(env.es.model.klong), int(env.es.model.kshort)


def feasible_actions(env, axis):
    """Exclude clipped actions so each comparison changes actual rank."""
    before = ranks(env)
    for label, delta in (("hold", 0), ("decrease", -1), ("increase", 1)):
        action = np.zeros(2, dtype=int)
        action[axis] = delta
        after = env.actions.apply(action, *before)
        if delta == 0 or after != before:
            yield label, action, after


def outcome(env, start_gap, start_fe, failure, done, horizon):
    gap = max(float(env.best_fitness - env.f_opt), float(env.target_fvalue - env.f_opt))
    success = not failure and env.best_fitness <= env.target_fvalue
    return dict(horizon=horizon, fe_used=int(env.es.neval - start_fe),
                end_gap=gap, log10_progress=None if failure else (math.log10(start_gap) - math.log10(gap)),
                success=int(success), done=int(done), failure_reason=failure,
                end_k_plus=ranks(env)[0], end_k_minus=ranks(env)[1])


def branch(env, action, after, rng_state, horizons, finish_mode, policy=None):
    """Do not mutate the source environment or its process-local RNG stream."""
    saved_rng = np.random.get_state()
    clone = copy.deepcopy(env)
    try:
        np.random.set_state(rng_state)
        start_fe = int(clone.es.neval)
        start_gap = float(clone.best_fitness - clone.f_opt)
        clone.es.model.set_complexity(*after)
        # The autonomous prefix is common to every branch; do not deliver it
        # again if continuation uses env.step().
        clone._cold_start_reward = 0.0
        clone._cold_start_evals = 0
        done = False
        failure = ""
        obs = clone.observation_getter.get()
        rows = []
        # The same absolute iteration horizons apply to all three actions.
        # A branch that terminates early is frozen at its terminal outcome.
        for iteration in range(1, max(horizons) + 1):
            if not done:
                obs, _, terminated, truncated, info = clone._step_iteration(
                    action if iteration == 1 else None)
                done = bool(terminated or truncated)
                failure = info.get("failure_reason", "")
            if iteration in horizons:
                rows.append(outcome(clone, start_gap, start_fe, failure, done, str(iteration)))
        if finish_mode != "none":
            while not done:
                if finish_mode == "ppo":
                    next_action, _ = policy.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = clone.step(next_action)
                else:
                    obs, _, terminated, truncated, info = clone._step_iteration(None)
                done = bool(terminated or truncated)
                failure = info.get("failure_reason", "")
            rows.append(outcome(clone, start_gap, start_fe, failure, done, "terminal"))
        return rows
    finally:
        np.random.set_state(saved_rng)
        clone.close()


def init_worker(model_path):
    import torch
    from ba_thesis_rl_dd_rcma_es.rl.ppo import OptimizerPPO
    global MODEL
    torch.set_num_threads(1)
    MODEL = OptimizerPPO.load(str(model_path), device="cpu")
    MODEL.policy.set_training_mode(False)


def probabilities(obs):
    import torch
    with torch.no_grad():
        tensor, _ = MODEL.policy.obs_to_tensor(obs)
        dist = MODEL.policy.get_distribution(tensor)
        return [d.probs.detach().cpu().numpy().reshape(-1).tolist() for d in dist.distribution]


def evaluate_seed(job):
    import torch
    from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
    from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS
    from ba_thesis_rl_dd_rcma_es.problems import Problem
    args, seed = job
    np.random.seed(seed)
    torch.manual_seed(seed + 2**32)
    problem = Problem(id_func=args.function, dim=args.dimension, seed=seed,
                      k_f=args.k_f, condition_number=args.condition_number)
    xmean, sigma = problem.get_initial_distribution()
    env = DdRcmaEnv(func=problem, x_opt=problem.x_opt, xmean0=xmean, sigma0=sigma,
                    feature_names=args.features, provider_classes=list(FEATURE_PROVIDERS),
                    max_evals=args.max_evals, target_fitness_gap=args.target_fitness_gap,
                    f_opt=problem.f_opt,
                    action_interval_scale=args.action_interval_scale,
                    optimizer_kwargs={"flg_covariance_cold_start": args.cold_start, "lam": args.population_size},
                    resample_initial_distribution=False)
    rows = []
    counts = defaultdict(int)
    axis = 0 if args.axis == "plus" else 1
    try:
        obs, info = env.reset(seed=seed)
        if MODEL.observation_space.shape != env.observation_space.shape:
            raise ValueError("Saved observation space does not match environment.")
        done = bool(info["terminated"] or info["truncated"])
        decision = 0
        while not done:
            action, _ = MODEL.predict(obs, deterministic=args.source_policy == "deterministic")
            current = ranks(env)
            rank = current[axis]
            if (rank in args.ranks and counts[rank] < args.states_per_rank
                    and env.es.neval >= args.min_evals):
                counts[rank] += 1
                model = env.es.model
                wait = float(model.t_wait_for_next_decrease)
                horizons = sorted({max(1, math.ceil(scale * wait)) for scale in args.horizon_scales})
                probs = probabilities(obs)
                rng_state = np.random.get_state()
                actions = list(feasible_actions(env, axis))
                state = dict(seed=seed, decision=decision, axis=args.axis,
                             start_fe=int(env.es.neval), start_iteration=int(env.es.t),
                             k_plus=current[0], k_minus=current[1],
                             start_gap=float(env.best_fitness - env.f_opt),
                             wait=wait, planned_horizons=json.dumps(horizons),
                             source_action_plus=int(action[0])-1, source_action_minus=int(action[1])-1,
                             policy_probs_plus=json.dumps(probs[0]), policy_probs_minus=json.dumps(probs[1]),
                             observation=json.dumps(obs.tolist()))
                for replicate in range(args.replicates):
                    # Replicate zero reproduces the actual source RNG state;
                    # other replicates sample fresh streams shared by siblings.
                    if replicate == 0:
                        common_rng = rng_state
                    else:
                        common_rng = np.random.RandomState(np.random.SeedSequence(
                            [seed, decision, replicate, 0xCF]).generate_state(1)[0]).get_state()
                    for label, signed, after in actions:
                        results = branch(env, signed, after, common_rng, horizons,
                                         args.finish_mode, MODEL)
                        for result in results:
                            rows.append({**state, "replicate": replicate, "action": label,
                                         "action_plus": int(signed[0]), "action_minus": int(signed[1]),
                                         "branch_k_plus": after[0], "branch_k_minus": after[1],
                                         **result})
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            decision += 1
        return rows, dict(seed=seed, decisions=decision, sampled_states=sum(counts.values()),
                          rank_counts=json.dumps(dict(counts)), source_success=int(info.get("success", False)),
                          source_evals=int(env.es.neval), source_failure=info.get("failure_reason", ""))
    finally:
        env.close()


def compare(a, h):
    """Positive means the alternative wins. Terminal: success then FE; local:
    success then FE for two successes, otherwise log progress. Numerical failure
    loses to a numerically valid branch. Local early success is not penalized.
    """
    if bool(a["failure_reason"]) != bool(h["failure_reason"]):
        return -1 if a["failure_reason"] else 1
    if a["failure_reason"] and h["failure_reason"]:
        return 0
    if a["success"] != h["success"]:
        return a["success"] - h["success"]
    if a["success"]:
        return int(np.sign(h["fe_used"] - a["fe_used"]))
    if a["horizon"] == "terminal":
        return 0  # both failed the target; no terminal winner
    delta = a["log10_progress"] - h["log10_progress"]
    return 0 if abs(delta) <= 1e-12 else int(np.sign(delta))


def summarize(rows):
    pairs = defaultdict(dict)
    for r in rows:
        pairs[(r["seed"], r["decision"], r["replicate"], r["horizon"])][r["action"]] = r
    groups = defaultdict(list)
    for p in pairs.values():
        h = p["hold"]
        for name in ("decrease", "increase"):
            if name not in p:
                continue
            a = p[name]
            groups[(h["k_plus"], h["k_minus"], h["horizon"], name)].append((a, h))
    result = []
    for (kp, km, horizon, name), group in sorted(groups.items()):
        wins = [compare(a, h) for a, h in group]
        progress = [a["log10_progress"] - h["log10_progress"] for a, h in group
                    if a["log10_progress"] is not None and h["log10_progress"] is not None]
        both_success = [(a, h) for a, h in group if a["success"] and h["success"]]
        result.append(dict(k_plus=kp, k_minus=km, horizon=horizon, action=name,
                           pairs=len(group), states=len({(a["seed"], a["decision"]) for a, _ in group}),
                           wins=wins.count(1), ties=wins.count(0), losses=wins.count(-1),
                           mean_log10_progress_delta=float(np.mean(progress)) if progress else None,
                           alternative_successes=sum(a["success"] for a, _ in group),
                           hold_successes=sum(h["success"] for _, h in group),
                           alternative_numerical_failures=sum(bool(a["failure_reason"]) for a, _ in group),
                           hold_numerical_failures=sum(bool(h["failure_reason"]) for _, h in group),
                           mean_fe_delta_both_success=float(np.mean([a["fe_used"]-h["fe_used"] for a,h in both_success])) if both_success else None))
    return result


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    from evaluate import (load_model_config, ACTION_MODE, EIGENVALUE_FEATURE_MODE,
                          DISREGARDED_FEATURE_MODE, COLD_START_MODE)
    from ba_thesis_rl_dd_rcma_es.features import select_feature_names
    from ba_thesis_rl_dd_rcma_es.problems import resolve_problem_parameters
    from tqdm.auto import tqdm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--function", default="rotated_cigar")
    parser.add_argument("--dimension", type=int, default=80)
    parser.add_argument("--k-f", type=int, default=4)
    parser.add_argument("--condition-number", type=float, default=1e6)
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=40000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--population-size-scale", type=float, default=None,
                        help="Population scale (default: saved training scale).")
    parser.add_argument("--axis", choices=("plus", "minus"), default="plus")
    parser.add_argument("--ranks", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--states-per-rank", type=int, default=1)
    parser.add_argument("--min-evals", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--horizon-scales", type=float, nargs="+", default=[0.2, 1., 2.])
    parser.add_argument("--source-policy", choices=("deterministic", "stochastic"), default="stochastic")
    parser.add_argument("--finish-mode", choices=("none", "hold", "ppo"), default="none")
    parser.add_argument("--target-fitness-gap", type=float, default=1e-12)
    args = parser.parse_args()
    if (min(args.n_runs, args.workers, args.states_per_rank, args.replicates) < 1
            or args.dimension < 3 or args.seed < 0 or args.seed + args.n_runs >= 2**32
            or args.min_evals < 0 or min(args.ranks) < 0
            or not math.isfinite(args.target_fitness_gap) or args.target_fitness_gap <= 0
            or any(not math.isfinite(s) or s <= 0 for s in args.horizon_scales)):
        parser.error("Invalid counts, seeds, ranks, or horizons.")
    args.model = args.model.resolve()
    config = load_model_config(args.model)
    settings = config["environment"]
    for key, expected in {"action_mode": ACTION_MODE, "eigenvalue_feature_mode": EIGENVALUE_FEATURE_MODE,
                          "disregarded_feature_mode": DISREGARDED_FEATURE_MODE,
                          "cold_start_mode": COLD_START_MODE}.items():
        if settings.get(key) != expected:
            raise ValueError(f"Incompatible {key}: {settings.get(key)!r}")
    args.features = select_feature_names(saved_features=config["features"])
    args.action_interval_scale = float(settings["action_interval_scale"])
    args.cold_start = config.get("optimizer", {}).get("flg_covariance_cold_start", True)
    args.max_evals = 10000 * args.dimension
    args.population_size_scale = resolve_population_size_scale(config, args.population_size_scale)
    args.population_size = population_size(args.dimension, args.population_size_scale)
    if args.max_evals < args.population_size:
        raise ValueError("max_evals must allow at least one generation.")
    args.k_f, args.condition_number = resolve_problem_parameters(args.function, args.dimension, args.k_f, args.condition_number)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(f"{args.function}, k_f={args.k_f}, condition={args.condition_number:g}, axis={args.axis}; "
          f"EMA; source={args.source_policy}; finish={args.finish_mode}", flush=True)
    rows, sources = [], []
    jobs = [(args, seed) for seed in range(args.seed, args.seed + args.n_runs)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker, initargs=(args.model,)) as pool:
        for result, source in tqdm(pool.map(evaluate_seed, jobs), total=len(jobs), desc="Source episodes"):
            rows.extend(result)
            sources.append(source)
            # Save completed seeds even if a later worker fails.
            write_csv(out / "branches.csv", rows)
            write_csv(out / "source_episodes.csv", sources)
    summary = summarize(rows)
    write_csv(out / "paired_summary.csv", summary)
    print("Rank (k+,k-) | horizon (iterations) | action | wins/ties/losses vs hold | pairs | mean log10 progress delta")
    for r in summary:
        d = r['mean_log10_progress_delta']
        print(f"({r['k_plus']},{r['k_minus']}) | {r['horizon']:>8} | {r['action']:>8} | "
              f"{r['wins']}/{r['ties']}/{r['losses']} | {r['pairs']} | {d if d is None else round(d, 4)}")
    print(f"Sampled {sum(s['sampled_states'] for s in sources)} states; {len(rows)} outcomes. Output: {out}")
    if not rows:
        print("No matching states: change --ranks, --min-evals or --source-policy.")


if __name__ == "__main__":
    main()
