import numpy as np


ACTION_MODE = "additive_unit"


class ComplexityAction:
    """Apply signed unit changes to the dd-RCMA-ES model complexities."""

    def __init__(self, k_max: int, min_complexity: int = 0):
        if k_max <= 0:
            raise ValueError("k_max must be positive.")

        if min_complexity not in (0, 1) or 2 * min_complexity > k_max:
            raise ValueError("min_complexity must be 0 or 1 and fit on both sides.")
        self.k_max = int(k_max)
        self.min_complexity = int(min_complexity)

    @staticmethod
    def decode_action(action) -> np.ndarray:
        """Convert zero-based PPO categorical indices to signed actions."""
        action = np.asarray(action)
        if (
            action.shape != (2,)
            or action.dtype.kind not in "iuf"
            or not np.all(np.isfinite(action))
            or np.any(action != np.floor(action))
            or np.any((action < 0) | (action > 2))
        ):
            raise ValueError("Expected two discrete PPO action indices in {0, 1, 2}.")
        return action.astype(np.int64) - 1

    def apply(self, action, k_plus: int, k_minus: int) -> tuple[int, int]:
        if (k_plus < self.min_complexity or k_minus < self.min_complexity
                or k_plus + k_minus > self.k_max):
            raise ValueError("Invalid current model complexity.")

        action = np.asarray(action)
        if action.shape != (2,) or not np.all(np.isin(action, [-1, 0, 1])):
            raise ValueError("Expected two signed actions in {-1, 0, 1}.")

        # Apply decreases first, allowing a simultaneous transfer of capacity.
        current = np.array([k_plus, k_minus], dtype=np.int64)
        updated = np.maximum(
            current + np.minimum(action, 0).astype(np.int64), self.min_complexity
        )
        requested = np.maximum(action, 0).astype(np.int64)
        available = self.k_max - int(updated.sum())

        # If both request the last free slot, reject both increases to avoid
        # systematically favoring either component.
        if int(requested.sum()) <= available:
            updated += requested

        return int(updated[0]), int(updated[1])

    def candidate_counts(self, k_plus: int, k_minus: int, n: int) -> tuple[int, int]:
        """Return whether one additional disregarded direction fits on each side."""
        max_plus, _ = self.apply([1, -1], k_plus, k_minus)
        _, max_minus = self.apply([-1, 1], k_plus, k_minus)
        disregarded = n - k_plus - k_minus
        q_plus = min(max(0, max_plus - k_plus), disregarded)
        q_minus = min(max(0, max_minus - k_minus), disregarded)
        return q_plus, q_minus
