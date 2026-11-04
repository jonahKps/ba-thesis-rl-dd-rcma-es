import numpy as np

from .base import FeatureProvider, feature
from .context import ObservationContext


DISREGARDED_FEATURE_MODE = "log_normalized"


LEGACY_FEATURE_NAMES = {
    "discarded_plus_first": "disregarded_plus_first",
    "discarded_minus_first": "disregarded_minus_first",
}


class DisregardedDirectionFeatures(FeatureProvider):
    """Features describing the normalized logarithmic strength of disregarded covariance directions."""

    def __init__(self, requested_features: list[str]):
        super().__init__([LEGACY_FEATURE_NAMES.get(name, name) for name in requested_features])
        # preserve the feature IDs and CSV headers of existing runs
        for old, new in LEGACY_FEATURE_NAMES.items():
            if old in requested_features:
                self._features[old] = self._features[new]
                if new not in requested_features:
                    del self._features[new]
        self._cached_strengths = None

    def set_context(self, context: ObservationContext) -> None:
        super().set_context(context)
        self._cached_strengths = None

    def reset(self) -> None:
        self._cached_strengths = None

    def _strengths(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cached_strengths is not None:
            return self._cached_strengths

        context = self.context
        q_plus = context.q_plus
        q_minus = context.q_minus

        if q_plus < 0 or q_minus < 0:
            raise ValueError("Candidate counts must be nonnegative.")

        if q_plus == 0 and q_minus == 0:
            empty = np.empty(0, dtype=float)
            self._cached_strengths = (empty, empty)
            return self._cached_strengths

        eigenvalues = np.asarray(
            context.eigenvalues_pre_projection,
            dtype=float,
        )
        gamma = context.gamma_star

        if eigenvalues.shape != (context.n,):
            raise ValueError("Expected n eigenvalues.")

        if not np.all(np.isfinite(eigenvalues)):
            raise ValueError("Eigenvalues must be finite.")

        if np.any(eigenvalues <= 0):
            raise ValueError("Eigenvalues must be positive.")

        if np.any(np.diff(eigenvalues) > 0):
            raise ValueError("Eigenvalues must be sorted in descending order.")

        if gamma is None or not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma_star must be positive and finite.")

        remaining = context.n - context.k_plus - context.k_minus

        if remaining < 0 or max(q_plus, q_minus) > remaining:
            raise ValueError("Invalid number of candidate directions.")

        k_plus = context.k_plus
        k_minus = context.k_minus
        n = context.n

        positive = eigenvalues[k_plus:k_plus + q_plus]

        negative = eigenvalues[n - k_minus - q_minus:n - k_minus][::-1]

        # Compute log ratios as differences to avoid overflow or underflow.
        log_gamma = np.log(gamma)
        positive_log = np.maximum(0.0, np.log(positive) - log_gamma)
        negative_log = np.maximum(0.0, log_gamma - np.log(negative))

        positive_strengths = positive_log / (1.0 + positive_log)
        negative_strengths = negative_log / (1.0 + negative_log)

        self._cached_strengths = (positive_strengths, negative_strengths)
        return self._cached_strengths

    @feature()
    def disregarded_plus_first(self) -> float:
        positive, _ = self._strengths()
        return float(positive[0]) if positive.size else 0.0

    @feature()
    def disregarded_minus_first(self) -> float:
        _, negative = self._strengths()
        return float(negative[0]) if negative.size else 0.0
