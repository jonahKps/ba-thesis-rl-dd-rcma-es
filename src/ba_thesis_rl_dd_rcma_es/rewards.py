import numpy as np


class FitnessProgressReward:
    """Online log-fitness progress minus evaluation and complexity costs."""

    def __init__(self, initial_gap: float, target_gap: float, max_evals: int,
                 k_max: int, alpha_cost: float = 0.0):
        if not np.isfinite(initial_gap) or initial_gap <= 0:
            raise ValueError("Initial fitness gap must be finite and positive.")
        if not np.isfinite(target_gap) or target_gap <= 0:
            raise ValueError("Target fitness gap must be finite and positive.")
        if max_evals <= 0 or k_max <= 0:
            raise ValueError("Evaluation budget and maximum complexity must be positive.")
        if not np.isfinite(alpha_cost) or alpha_cost < 0:
            raise ValueError("alpha_cost must be finite and nonnegative.")

        self.target_gap = target_gap
        self.log_initial = float(np.log(initial_gap))
        self.log_range = self.log_initial - float(np.log(target_gap))
        self.max_evals = max_evals
        self.k_max = k_max
        self.alpha_cost = alpha_cost
        self.progress = 0.0
        self.n_evals = 0

    def _cost(self, n_evals: int, k_plus: int, k_minus: int) -> float:
        if k_plus < 0 or k_minus < 0 or k_plus + k_minus > self.k_max:
            raise ValueError("Invalid model complexity.")
        if not self.n_evals <= n_evals <= self.max_evals:
            raise ValueError("Invalid cumulative evaluation count.")
        delta = n_evals - self.n_evals
        self.n_evals = n_evals
        return delta / self.max_evals * (
            1.0 + self.alpha_cost * (k_plus + k_minus) / self.k_max
        )

    def record_step(self, best_gap: float, n_evals: int, k_plus: int,
                    k_minus: int) -> float:
        if not np.isfinite(best_gap):
            raise FloatingPointError("Non-finite best fitness gap.")
        if best_gap <= self.target_gap:
            progress = 1.0
        elif self.log_range <= 0:
            # An absolute target can be looser than the initial mean fitness.
            # Reward the first sampled target hit, not the initial mean itself.
            progress = 0.0
        else:
            progress = float(np.clip(
                (self.log_initial - np.log(best_gap)) / self.log_range, 0.0, 1.0
            ))
        progress = max(self.progress, progress)
        cost = self._cost(n_evals, k_plus, k_minus)
        reward = progress - self.progress - cost
        self.progress = progress
        return reward

    def record_failure(self, n_evals: int, k_plus: int, k_minus: int) -> float:
        # A numerical failure must not be rewarded for terminating early.
        # Charge unused budget at maximum complexity and forfeit earned progress.
        cost = self._cost(n_evals, k_plus, k_minus)
        remaining_cost = (self.max_evals - n_evals) / self.max_evals * (1.0 + self.alpha_cost)
        reward = -self.progress - cost - remaining_cost
        self.progress = 0.0
        return reward
