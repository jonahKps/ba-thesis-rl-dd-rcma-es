"""Compute original dd-RCMA-ES ERTs for every distinct training case."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import math
from pathlib import Path
from statistics import median

from ba_thesis_rl_dd_rcma_es.config import load_yaml_mapping
from ba_thesis_rl_dd_rcma_es.problem_sets import resolve_training_set
from ba_thesis_rl_dd_rcma_es.reward_references import training_cases, reference_scales
from ba_thesis_rl_dd_rcma_es.rl.validation import run_original_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-set', type=Path, default=Path('configs/problem_sets/training_set_v1.yaml'))
    parser.add_argument('--output', type=Path, default=Path('configs/rewards/reference_ert_v1.json'))
    parser.add_argument('--runs-per-problem', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20000)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-evals', type=int, default=None)
    parser.add_argument('--target-fitness-gap', type=float, default=1e-12)
    parser.add_argument('--disable-cold-start', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'{args.output} already exists; choose a new output path.')
    if args.workers < 1 or args.runs_per_problem < 1 or not 0 <= args.seed < args.seed + args.runs_per_problem <= 2**32:
        parser.error('Invalid workers, run count or seed range.')
    if not math.isfinite(args.target_fitness_gap) or args.target_fitness_gap <= 0:
        parser.error('Target must be finite and positive.')
    grid = resolve_training_set(load_yaml_mapping(args.training_set))
    args.training_problems = grid
    args.dimension = grid['dimension']
    args.max_evals = 10000 * args.dimension if args.max_evals is None else args.max_evals
    if args.max_evals < 1:
        parser.error('Budget must be positive.')
    cases = training_cases(args)
    args.validation_problems = {'dimension': args.dimension, 'problems': cases}
    args.validation_seed = args.seed
    args.validation_runs_per_problem = args.runs_per_problem
    args.n_envs = args.workers
    args.validation_count = 0  # These are reference runs, not policy validation.
    rows = run_original_validation(args)
    reference = dict(version=1, max_evals=args.max_evals,
                     target_fitness_gap=args.target_fitness_gap,
                     cold_start=not args.disable_cold_start, seed=args.seed,
                     runs_per_problem=args.runs_per_problem, cases=[])
    for i, case in enumerate(cases):
        runs = [row for row in rows if row['case_id'] == i]
        if len(runs) != args.runs_per_problem:
            raise ValueError(f'Incomplete reference case: {case}')
        successes = sum(int(row['success']) for row in runs)
        total = sum(int(row['n_evals']) for row in runs)
        if not successes:
            raise ValueError(f'No successful original runs for {case}; cannot normalize.')
        reference['cases'].append(dict(**case, successes=successes, total_evals=total))
        print(f'{case}: {successes}/{len(runs)}, ERT={total / successes:.2f}')
    scales = reference_scales(reference, args)
    print(f"Median reference ERT: {median(row['total_evals'] / row['successes'] for row in reference['cases']):.2f}")
    print(f'Scale range: {min(scales.values()):.4f} - {max(scales.values()):.4f}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(reference, file, indent=2, allow_nan=False)
        file.write('\n')
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
