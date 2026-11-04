# Adapted from Oedingen et al. (2026):
# https://github.com/MarcOedingen/RL_CMA-ES_Multimodality
# Original: rl_setup/feature_utils/observation_getter.py
# Modified, Jonah Kapski (2026).

import numpy as np

from .base import FeatureProvider
from .context import ObservationContext


class ObservationGetter:
    """Manage selected observation features."""

    def __init__(
        self,
        feature_names: list[str],
        provider_classes: list[type[FeatureProvider]],
    ):
        if len(feature_names) != len(set(feature_names)):
            raise ValueError("Duplicate feature names in configuration.")

        self.feature_names = list(feature_names)
        self.providers = [
            provider_class(self.feature_names)
            for provider_class in provider_classes
        ]

        # collect registered features
        self.features = {}

        for provider in self.providers:
            for name, fn in provider.feature_methods().items():
                if name in self.features:
                    raise ValueError(f"Duplicate feature: {name}")

                self.features[name] = fn

        missing = [
            name for name in self.feature_names
            if name not in self.features
        ]

        if missing:
            raise ValueError(f"Unknown features: {missing}")

        # update providers containing selected features
        self.active_providers = [
            provider for provider in self.providers
            if provider.feature_methods()
        ]

        self.last_iteration = None

    def reset(self, context: ObservationContext) -> None:
        self.last_iteration = context.iteration

        for provider in self.active_providers:
            provider.set_context(context)
            provider.reset()

    def update_after_tell(self, context: ObservationContext) -> None:
        if self.last_iteration is None:
            raise RuntimeError("Call reset() before updating features.")

        if context.iteration <= self.last_iteration:
            raise ValueError("Context iteration must be greater than last iteration.")

        for provider in self.active_providers:
            provider.set_context(context)
            provider.update_after_tell()

        self.last_iteration = context.iteration

    def get(self) -> np.ndarray:
        return np.asarray([self.features[name]() for name in self.feature_names], dtype=np.float32)

    @property
    def observation_size(self) -> int:
        return len(self.feature_names)
