import numpy as np

from .base import FeatureProvider, feature
from .context import ObservationContext


DISREGARDED_FEATURE_MODE = "log_normalized_ema"


class DisregardedDirectionFeatures(FeatureProvider):
    """Features describing the normalized logarithmic strength of disregarded covariance directions."""

    def __init__(self, requested_features: list[str]):
        super().__init__(requested_features)
        self.reset()

    def set_context(self, context: ObservationContext) -> None:
        super().set_context(context)
        self._cached_strengths = None

    def reset(self) -> None:
        self._cached_strengths = None
        self._ema = [None, None]
        self._ema_complexity = None

    def update_after_tell(self) -> None:
        context = self.context

        # Cold start has no actual projection; do not smooth placeholder ones.
        if not context.projection_available:
            self._ema = [None, None]
            self._ema_complexity = None
            return

        # Either rank changes the discarded spectrum and its reference gamma.
        # Reset both histories on an actual change, not a requested action.
        complexity = (context.k_plus, context.k_minus)
        if complexity != self._ema_complexity:
            self._ema = [None, None]
            self._ema_complexity = complexity

        alpha = 1.0 / context.n
        for i, strengths in enumerate(self._strengths()):
            if not strengths.size:
                # Unavailable candidate: expose zero and discard stale history.
                self._ema[i] = None
                continue
            value = float(strengths[0])
            previous = self._ema[i]
            self._ema[i] = value if previous is None else (
                (1.0 - alpha) * previous + alpha * value
            )

    def _first(self, index: int) -> float:
        value = self._ema[index]
        return 0.0 if value is None else float(value)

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
        return self._first(0)

    @feature()
    def disregarded_minus_first(self) -> float:
        return self._first(1)
