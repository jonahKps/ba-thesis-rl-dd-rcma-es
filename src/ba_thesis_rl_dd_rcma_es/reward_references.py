"""Fixed original-optimizer references for episode-wise reward scaling."""

from itertools import product
import math
from statistics import median

from .problems import resolve_problem_parameters


def case_key(function, dimension, k_f, condition_number):
    return (function, dimension, k_f, condition_number)


def training_cases(args):
    """Canonical, distinct cases from the resolved training grid."""
    if args.training_problems is None:
        return [dict(function=args.function, dimension=args.dimension,
                     k_f=args.k_f, condition_number=args.condition_number)]
    cases = {}
    for group in args.training_problems["problems"]:
        name = group["function"]
        for k, cond in product(group["k_f"], group["condition_number"]):
            k, cond = resolve_problem_parameters(name, args.dimension, k, cond)
            cases[case_key(name, args.dimension, k, cond)] = dict(
                function=name, dimension=args.dimension, k_f=k, condition_number=cond)
    return list(cases.values())


def reference_scales(reference, args):
    """Validate the snapshot and return a case -> positive scale mapping."""
    if reference is None:
        return {}
    if args.target_fitness_gap is None:
        raise ValueError("Reference scaling currently requires an absolute fitness target.")
    if reference.get("version") != 1:
        raise ValueError("Unsupported reward reference version.")
    for name, expected in {
        "max_evals": args.max_evals,
        "target_fitness_gap": args.target_fitness_gap,
        "cold_start": not args.disable_cold_start,
    }.items():
        if reference.get(name) != expected:
            raise ValueError(f"Reward reference mismatch: {name} (expected {expected}).")
    start, count = reference["seed"], reference["runs_per_problem"]
    if type(start) is not int or type(count) is not int or count < 1 or not 0 <= start < start + count <= 2**32:
        raise ValueError("Invalid reference seed range.")
    if args.validation_count and max(start, args.validation_seed) < min(
        start + count, args.validation_seed + args.validation_runs_per_problem
    ):
        raise ValueError("Reward reference and validation seeds overlap.")
    erts = {}
    for row in reference["cases"]:
        key = case_key(row["function"], row["dimension"], row["k_f"], row["condition_number"])
        successes, total = row["successes"], row["total_evals"]
        if (key in erts or type(successes) is not int or not 0 < successes <= count
                or type(total) is not int or not successes <= total <= count * args.max_evals):
            raise ValueError(f"Invalid or duplicate reference case: {key}.")
        value = total / successes
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid reference ERT: {key}.")
        erts[key] = value
    expected = {case_key(**case) for case in training_cases(args)}
    if erts.keys() != expected:
        raise ValueError(f"Reward reference coverage mismatch: missing={expected - erts.keys()}, "
                         f"extra={erts.keys() - expected}.")
    global_ert = median(erts.values())
    return {key: global_ert / value for key, value in erts.items()}
