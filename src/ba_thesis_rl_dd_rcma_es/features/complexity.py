import numpy as np

from .base import FeatureProvider, feature


class ComplexityFeatures(FeatureProvider):
    """Features describing model complexity and covariance adaptation progress."""

    def __init__(self, requested_features: list[str]):
        super().__init__(requested_features)
        self._action_ema = np.zeros(2, dtype=float)
        self._adaptation_progress = np.zeros(2, dtype=float)
        self._previous_k = np.zeros(2, dtype=int)
        self._covariance_active_before_step = False

    def reset(self) -> None:
        self._action_ema.fill(0.0)
        self._adaptation_progress.fill(0.0)
        self._previous_k[:] = [self.context.k_plus, self.context.k_minus]
        self._covariance_active_before_step = bool(self.context.es.flg_c_update)

    def update_after_tell(self) -> None:
        context = self.context

        if {"action_plus_ema", "action_minus_ema"} & self.requested:
            if context.last_action is not None:
                action = np.asarray(context.last_action, dtype=float)
                if action.shape != (2,) or not np.all(np.isfinite(action)):
                    raise ValueError("Expected two finite last-action values.")

                c = 1.0 / np.sqrt(context.n)
                self._action_ema = (1.0 - c) * self._action_ema + c * action

        if {"k_plus_adaptation_progress", "k_minus_adaptation_progress"} & self.requested:
            current_k = np.array([context.k_plus, context.k_minus], dtype=int)
            es = context.es
            model = es.model

            # Account for the iteration just completed. The original heuristic's
            # learning-rate scale is c1 + c_mu * sum(abs(weights)).
            if self._covariance_active_before_step and es.flg_covariance_update:
                effective_rate = float(
                    model.cone + model.cmu * np.sum(np.abs(model.wc))
                )
                waiting_scale = float(model.beta_wait)

                if (
                    not np.isfinite(effective_rate)
                    or effective_rate < 0.0
                    or not np.isfinite(waiting_scale)
                    or waiting_scale <= 0.0
                ):
                    raise ValueError("Invalid covariance adaptation parameters.")

                # Keep the accumulated progress unbounded. Only normalize
                # when exposing the feature, so information is never clipped.
                self._adaptation_progress += effective_rate / waiting_scale

            # An increase happens before the optimizer step. Reset AFTER adding
            # the previous adaptation progress so the new directions start at 0.
            self._adaptation_progress[current_k > self._previous_k] = 0.0
            self._previous_k[:] = current_k
            self._covariance_active_before_step = bool(es.flg_c_update)

    @feature()
    def k_plus(self) -> float:
        context = self.context
        return float(np.log1p(context.k_plus) / np.log1p(context.n))

    @feature()
    def k_minus(self) -> float:
        context = self.context
        return float(np.log1p(context.k_minus) / np.log1p(context.n))

    @feature()
    def action_plus_ema(self) -> float:
        return float(self._action_ema[0])

    @feature()
    def action_minus_ema(self) -> float:
        return float(self._action_ema[1])

    @feature()
    def k_plus_adaptation_progress(self) -> float:
        p = self._adaptation_progress[0]
        return float(p / (1.0 + p))

    @feature()
    def k_minus_adaptation_progress(self) -> float:
        p = self._adaptation_progress[1]
        return float(p / (1.0 + p))


class ComplexityBudgetFeatures(FeatureProvider):
    """Fraction of the shared model-complexity budget that remains unused."""

    @feature()
    def complexity_budget(self) -> float:
        context = self.context
        k_max = context.es.model.kmax
        remaining = k_max - context.k_plus - context.k_minus
        if k_max < 2 or min(context.k_plus, context.k_minus) < 1 or remaining < 0:
            raise ValueError("Invalid model complexity budget.")
        return float(remaining / k_max)
