import numpy as np


class FitnessProgressReward:
    """Terminal log-fitness progress minus the evaluation cost."""

    def __init__(self, initial_gap: float, target_gap: float, max_evals: int):
        if not np.isfinite(initial_gap) or initial_gap <= 0:
            raise ValueError("Initial fitness gap must be finite and positive.")
        if not np.isfinite(target_gap) or target_gap <= 0:
            raise ValueError("Target fitness gap must be finite and positive.")
        if max_evals <= 0:
            raise ValueError("Evaluation budget must be positive.")
        self.target_gap = target_gap
        self.log_initial = float(np.log(initial_gap))
        self.log_range = self.log_initial - float(np.log(target_gap))
        self.max_evals = max_evals
        self.progress = 0.0
        self.n_evals = 0

    def _cost(self, n_evals: int) -> float:
        if not self.n_evals <= n_evals <= self.max_evals:
            raise ValueError("Invalid cumulative evaluation count.")
        delta = n_evals - self.n_evals
        self.n_evals = n_evals
        return delta / self.max_evals

    def record_step(self, best_gap: float, n_evals: int, *,
                    episode_end: bool = False) -> float:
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
        cost = self._cost(n_evals)
        reward = (progress if episode_end else 0.0) - cost
        self.progress = progress
        return reward

    def record_failure(self, n_evals: int) -> float:
        # Charge the full evaluation budget and pay no terminal progress.
        cost = self._cost(n_evals)
        remaining_cost = (self.max_evals - n_evals) / self.max_evals
        self.progress = 0.0
        return -cost - remaining_cost
