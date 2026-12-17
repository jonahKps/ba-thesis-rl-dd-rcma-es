import numpy as np

from .base import FeatureProvider, feature


EIGENVALUE_FEATURE_MODE = "log_continuous_utilization_second_min"


class EigenvalueFeatures(FeatureProvider):
    """Features describing the normalized logarithmic strength of retained eigenvalues."""

    @staticmethod
    def _log_strengths(eigenvalues, sign: int) -> np.ndarray:
        s = np.asarray(eigenvalues, dtype=float)
        if not np.all(np.isfinite(s)) or np.any(s <= 0.0):
            raise FloatingPointError("Invalid retained covariance eigenvalues.")
        # Guard against numerical deviations from the neutral eigenvalue 1.
        return np.maximum(0.0, sign * np.log(s))

    @staticmethod
    def _normalize(strength: float) -> float:
        return float(strength / (1.0 + strength))

    @feature()
    def eigen_util_plus_continuous(self) -> float:
        if self.context.k_plus == 0:
            return 0.0

        strengths = self._log_strengths(self.context.s_plus, sign=1)
        return float(np.mean(strengths / (1.0 + strengths)))

    @feature()
    def eigen_util_minus_continuous(self) -> float:
        if self.context.k_minus == 0:
            return 0.0

        strengths = self._log_strengths(self.context.s_minus, sign=-1)
        return float(np.mean(strengths / (1.0 + strengths)))

    @feature()
    def eigen_util_plus_min(self) -> float:
        if self.context.k_plus == 0:
            return 0.0

        strengths = self._log_strengths(self.context.s_plus, sign=1)
        return self._normalize(np.min(strengths))

    @feature()
    def eigen_util_minus_min(self) -> float:
        if self.context.k_minus == 0:
            return 0.0

        strengths = self._log_strengths(self.context.s_minus, sign=-1)
        return self._normalize(np.min(strengths))

    @feature()
    def eigen_util_plus_second_min(self) -> float:
        if self.context.k_plus < 2:
            return 0.0

        strengths = self._log_strengths(self.context.s_plus, sign=1)
        return self._normalize(np.partition(strengths, 1)[1])

    @feature()
    def eigen_util_minus_second_min(self) -> float:
        if self.context.k_minus < 2:
            return 0.0

        strengths = self._log_strengths(self.context.s_minus, sign=-1)
        return self._normalize(np.partition(strengths, 1)[1])
