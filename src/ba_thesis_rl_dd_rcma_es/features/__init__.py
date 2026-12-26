from .complexity import ComplexityBudgetFeatures, ComplexityFeatures
from .diagonal import DiagonalFeatures
from .disregarded import DisregardedDirectionFeatures
from .eigenvalues import EigenvalueFeatures
from .progress import ProgressFeatures
from .spectral import SpectralFeatures


FEATURE_PROVIDERS = (
    ComplexityFeatures,
    EigenvalueFeatures,
    ProgressFeatures,
    DisregardedDirectionFeatures,
    ComplexityBudgetFeatures,
    SpectralFeatures,
    # DiagonalFeatures,
)

# Ablate related feature pairs together; retain the canonical observation order.
FEATURE_GROUPS = {
    "complexity": ("k_plus", "k_minus"),
    "action_ema": ("action_plus_ema", "action_minus_ema"),
    "adaptation_progress": ("k_plus_adaptation_progress", "k_minus_adaptation_progress"),
    "eigen_utilization": ("eigen_util_plus_continuous", "eigen_util_minus_continuous"),
    "eigen_weakest": ("eigen_util_plus_min", "eigen_util_minus_min"),
    "eigen_second_weakest": ("eigen_util_plus_second_min", "eigen_util_minus_second_min"),
    "population_rank": ("pop_rank_ema",),
    "adaptive_progress": ("pop_rank_ema_fast", "pop_rank_ema_slow"),
    "disregarded_directions": ("disregarded_plus_first", "disregarded_minus_first"),
    "complexity_budget": ("complexity_budget",),
    "eigen_growth": ("eigen_growth_plus_min", "eigen_growth_minus_min",
                     "eigen_growth_plus_second_min", "eigen_growth_minus_second_min"),
    "internal_gap": ("eigen_internal_gap_plus", "eigen_internal_gap_minus"),
    "boundary_gap": ("eigen_boundary_gap_plus", "eigen_boundary_gap_minus"),
}

OPTIONAL_GROUPS = frozenset({"adaptive_progress", "eigen_growth", "internal_gap", "boundary_gap"})


def select_feature_names(disabled_groups=(), saved_features=None, *, enabled_groups=()):
    names = [method._feature_name for cls in FEATURE_PROVIDERS
             for method in vars(cls).values() if getattr(method, "_is_feature", False)]
    grouped = [name for group in FEATURE_GROUPS.values() for name in group]
    if len(names) != len(set(names)) or grouped != names:
        raise ValueError("Feature groups do not match the canonical observation order.")
    if saved_features is not None:
        canonical = list(saved_features)
        if not canonical or canonical != [name for name in names if name in canonical]:
            raise ValueError("Saved observation features are unknown, duplicated or out of order.")
        return list(saved_features)
    disabled_groups = set(disabled_groups) | (OPTIONAL_GROUPS - set(enabled_groups))
    unknown = (disabled_groups | set(enabled_groups)) - FEATURE_GROUPS.keys()
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
    disabled = {name for group in disabled_groups for name in FEATURE_GROUPS[group]}
    selected = [name for name in names if name not in disabled]
    if not selected:
        raise ValueError("At least one observation feature is required.")
    return selected
