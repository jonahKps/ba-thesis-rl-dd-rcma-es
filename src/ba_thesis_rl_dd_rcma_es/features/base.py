# Adapted from Oedingen et al. (2026):
# https://github.com/MarcOedingen/RL_CMA-ES_Multimodality
# Original: rl_setup/feature_utils/feature_base.py
# Modified, Jonah Kapski (2026).

from collections.abc import Callable
from .context import ObservationContext


FeatureFn = Callable[[], float]


def feature(name: str | None = None):
    """Decorator to mark methods as features."""

    def decorator(func):
        func._is_feature = True
        func._feature_name = name or func.__name__.lstrip("_")
        return func

    return decorator


class FeatureProvider:
    """Base class for all features."""

    def __init__(self, requested_features: list[str]):
        self.requested = set(requested_features)
        self.context: ObservationContext | None = None
        self._features: dict[str, FeatureFn] = {}

        for attr in self.__class__.__dict__.values():
            if not callable(attr) or not getattr(attr, "_is_feature", False):
                continue

            name = attr._feature_name

            if name in self.requested:
                if name in self._features:
                    raise ValueError(f"Duplicate feature: {name}")

                self._features[name] = attr.__get__(self, self.__class__)

    def set_context(self, context: ObservationContext) -> None:
        self.context = context

    def reset(self) -> None:
        pass

    def update_after_tell(self) -> None:
        pass

    def feature_methods(self) -> dict[str, FeatureFn]:
        return self._features
