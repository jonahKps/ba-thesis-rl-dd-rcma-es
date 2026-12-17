"""Weighted problem-family sampling with reproducible per-episode draws."""

from itertools import product
import math

import numpy as np

from .problems import PROBLEM_IDS, resolve_problem_parameters


def resolve_training_set(config: dict, dimension: int | None = None) -> dict:
    """Validate and expand a fixed-dimension training set into JSON-safe groups."""
    if not isinstance(config, dict) or set(config) - {"dimension", "problems"}:
        raise ValueError("Training set requires dimension and problems keys only.")
    dim = config.get("dimension", dimension)
    if type(dim) is not int or dim < 2 or (dimension is not None and dim != dimension):
        raise ValueError("Training set dimension must match the fixed training dimension (>= 2).")
    entries = config.get("problems")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Training set must contain at least one problem group.")
    groups = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"function", "weight", "k_f", "condition_number"}:
            raise ValueError("Unknown or invalid training problem group keys.")
        name = entry.get("function")
        if not isinstance(name, str) or name not in PROBLEM_IDS:
            raise ValueError(f"Unknown training function: {name}")
        if name == "fourblock_rotated_ellipsoid" and dim < 4:
            raise ValueError("Four-block rotation requires dimension >= 4.")
        weight = entry.get("weight", 1)
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Problem weight must be finite and positive.")

        def choices(key):
            values = entry.get(key)
            values = values if isinstance(values, list) else [values]
            if key == "condition_number":
                # PyYAML may interpret scientific notation without an exponent sign as text.
                try:
                    values = [float(v) if isinstance(v, str) else v for v in values]
                except ValueError as exc:
                    raise ValueError(f"Invalid {key} values in {name}.") from exc
            if not values or any(v is not None and type(v) not in (int, float) for v in values):
                raise ValueError(f"Invalid {key} values in {name}.")
            if len(set(values)) != len(values):
                raise ValueError(f"Duplicate {key} values in {name}.")
            return values

        # Preserve the rectangular grid in the snapshot, including explicit null defaults.
        k_values = choices("k_f")
        conditions = choices("condition_number")
        for k, condition in product(k_values, conditions):
            resolve_problem_parameters(name, dim, k, condition)
        groups.append({"function": name, "weight": float(weight),
                       "k_f": k_values, "condition_number": conditions})
    if not math.isfinite(sum(group["weight"] for group in groups)):
        raise ValueError("Sum of problem weights must be finite.")
    return {"dimension": dim, "problems": groups}


def sample_training_problem(config: dict, episode_seed: int) -> dict:
    # Independent RNG stream: sampling cannot perturb optimizer or problem RNG.
    rng = np.random.default_rng(np.random.SeedSequence([episode_seed, 0x50534554]))
    groups = config["problems"]
    weights = np.asarray([group["weight"] for group in groups], dtype=float)
    group = groups[int(rng.choice(len(groups), p=weights / weights.sum()))]
    k_values = group["k_f"]
    conditions = group["condition_number"]
    k_f, condition = resolve_problem_parameters(
        group["function"], config["dimension"],
        k_values[int(rng.integers(len(k_values)))],
        conditions[int(rng.integers(len(conditions)))],
    )
    return {"function": group["function"], "k_f": k_f, "condition_number": condition}


def resolve_validation_set(config: dict, dimension: int) -> dict:
    """Expand a fixed grid; each distinct configuration is evaluated once per seed."""
    if not isinstance(config, dict):
        raise ValueError("Validation set must be a mapping.")
    entries = config.get("problems")
    if isinstance(entries, list) and any(isinstance(e, dict) and "weight" in e for e in entries):
        raise ValueError("Validation sets do not accept sampling weights.")
    grid = resolve_training_set(config, dimension)
    dimension = grid["dimension"]
    cases = []
    seen = set()
    for group in grid["problems"]:
        name = group["function"]
        for k, condition in product(group["k_f"], group["condition_number"]):
            k, condition = resolve_problem_parameters(name, dimension, k, condition)
            key = (name, k, condition)
            if key in seen:
                raise ValueError(f"Duplicate validation configuration: {key}")
            seen.add(key)
            cases.append({"function": name, "k_f": k, "condition_number": condition})
    # Scalar entries make the saved snapshot independent of the source YAML.
    return {"dimension": dimension, "problems": cases}


def resolve_evaluation_set(config: dict) -> list[dict]:
    """Expand a deterministic evaluation grid, optionally across dimensions."""
    if not isinstance(config, dict) or set(config) - {"dimension", "problems"}:
        raise ValueError("Evaluation set accepts dimension and problems keys only.")
    entries = config.get("problems")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Evaluation set must contain at least one problem group.")
    cases, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or "weight" in entry:
            raise ValueError("Evaluation groups must be mappings without sampling weights.")
        group = dict(entry)
        dims = group.pop("dimension", config.get("dimension"))
        dims = dims if isinstance(dims, list) else [dims]
        if not dims or any(type(dim) is not int or dim < 2 for dim in dims):
            raise ValueError("Evaluation dimensions must be integers >= 2.")
        for dim in dims:
            grid = resolve_validation_set({"dimension": dim, "problems": [group]}, dim)
            for case in grid["problems"]:
                key = (case["function"], dim, case["k_f"], case["condition_number"])
                if key in seen:
                    raise ValueError(f"Duplicate evaluation configuration: {key}")
                seen.add(key)
                cases.append({"dimension": dim, **case})
    return cases
