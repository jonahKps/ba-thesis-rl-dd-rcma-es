# Based on diagonal decoding adaptation by Akimoto and Hansen (2026)
# https://github.com/akimotolab/RCMA
# Original: code/ddrcma.py

import numpy as np

from .base import FeatureProvider, feature


class DiagonalFeatures(FeatureProvider):
    """Features describing diagonal decoding adaptation and damping."""

    def __init__(self, requested_features: list[str]):
        super().__init__(requested_features)
        self._m_ema = None
        self._n_ema = None

    def reset(self) -> None:
        n = self.context.n
        self._m_ema = np.zeros(n, dtype=float)
        self._n_ema = np.zeros(n, dtype=float)

    def update_after_tell(self) -> None:
        if not {"diagonal_change", "diagonal_change_undamped"} & self.requested:
            return

        context = self.context
        n = context.n

        if context.d_before is None or context.d_after is None:
            raise ValueError("Missing diagonal values for adaptation features.")

        d_before = np.asarray(context.d_before, dtype=float)
        d_after = np.asarray(context.d_after, dtype=float)

        if d_before.shape != (n,) or d_after.shape != (n,):
            raise ValueError("Expected n diagonal values before and after the update.")

        if not np.all(np.isfinite(d_before)) or not np.all(np.isfinite(d_after)):
            raise ValueError("Diagonal values must be finite.")

        if np.any(d_before <= 0) or np.any(d_after <= 0):
            raise ValueError("Diagonal values must be positive.")

        beta = context.beta_used

        if beta is None or not np.isfinite(beta) or beta < 1:
            raise ValueError("beta_used must be finite and at least 1.")

        log_change = np.log(d_after) - np.log(d_before)
        centered_change = log_change - np.mean(log_change)

        c = 1.0 / n

        self._m_ema = (
            (1.0 - c) * self._m_ema
            + c * centered_change
        )

        self._n_ema = (
            (1.0 - c) * self._n_ema
            + c * beta * centered_change
        )

    @feature()
    def beta_damping(self) -> float:
        beta = self.context.beta_current

        if beta is None or not np.isfinite(beta) or beta < 1:
            raise ValueError("beta_current must be finite and at least 1.")

        return float(1.0 - 1.0 / beta)

    @feature()
    def diagonal_change(self) -> float:
        return float(np.mean(np.abs(self._m_ema)))

    @feature()
    def diagonal_change_undamped(self) -> float:
        return float(np.mean(np.abs(self._n_ema)))
