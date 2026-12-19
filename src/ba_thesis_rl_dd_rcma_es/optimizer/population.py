"""Shared population-size convention for training and all comparisons."""

import math


def population_size(dimension: int, scale: float = 1.0) -> int:
    """Scale the original integer population size, rounding halves upwards."""
    if dimension < 3:
        raise ValueError("Dimension must be at least 3 for two retained directions.")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("population_size_scale must be finite and positive.")
    default = 4 + int(3 * math.log(dimension))
    scaled = default * scale
    if not math.isfinite(scaled):
        raise ValueError("Scaled population size must be finite.")
    size = math.floor(scaled + 0.5)
    if size < 3:
        raise ValueError("Scaled population size must be at least 3.")
    return size


def resolve_population_size_scale(config: dict, override: float | None = None) -> float:
    """Runs written before population scaling always used the original size."""
    return (config["optimizer"].get("population_size_scale", 1.0)
            if override is None else override)
