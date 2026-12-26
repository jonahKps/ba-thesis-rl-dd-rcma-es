# Based on the population rank EMA feature by Oedingen et al. (2026)
# https://github.com/MarcOedingen/RL_CMA-ES_Multimodality
# Original: rl_setup/feature_utils/pop_rank_ema_features.py

import math

import numpy as np
from scipy.stats import rankdata

from .spectral import reference_interval
from .base import FeatureProvider, feature


class ProgressFeatures(FeatureProvider):
    """Features describing population fitness progress."""

    def __init__(self, requested_features: list[str]):
        super().__init__(requested_features)
        self._adaptive = bool({"pop_rank_ema_fast", "pop_rank_ema_slow"} & self.requested)
        self.reset()

    def reset(self) -> None:
        self._fast = self._slow = 0.0
        self._pop_rank_ema = 0.0
        self._seen_any = False

    def update_after_tell(self) -> None:
        context = self.context

        if context.f_values is None or context.previous_f_values is None:
            return

        current = np.asarray(context.f_values, dtype=float)
        previous = np.asarray(context.previous_f_values, dtype=float)

        if current.ndim != 1 or previous.shape != current.shape or current.size == 0:
            raise ValueError("Expected two nonempty fitness arrays of equal length.")

        if not np.all(np.isfinite(current)) or not np.all(np.isfinite(previous)):
            raise ValueError("Population fitness values must be finite.")

        popsize = current.size
        ranks = rankdata(np.concatenate([current, previous]), method="average")

        current_ranks = ranks[:popsize]
        previous_ranks = ranks[popsize:]

        improvement = (np.sum(previous_ranks) - np.sum(current_ranks)) / popsize**2

        if self._adaptive:
            if not self._seen_any:
                self._fast = self._slow = float(improvement)
            else:
                # Preserve history on rank changes, update only the time constants.
                interval = reference_interval(context)
                self._fast += -math.expm1(-4.0 / interval) * (improvement - self._fast)
                self._slow += -math.expm1(-0.5 / interval) * (improvement - self._slow)

        if not self._seen_any:
            self._pop_rank_ema = float(improvement)
            self._seen_any = True
        else:
            c = 1.0 / context.n
            self._pop_rank_ema = ((1.0 - c) * self._pop_rank_ema + c * improvement)

    @feature()
    def pop_rank_ema(self) -> float:
        return float(self._pop_rank_ema)

    @feature()
    def pop_rank_ema_fast(self) -> float:
        return float(self._fast)

    @feature()
    def pop_rank_ema_slow(self) -> float:
        return float(self._slow)
