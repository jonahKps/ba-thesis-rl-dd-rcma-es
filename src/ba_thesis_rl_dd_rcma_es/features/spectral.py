"""Optional observations. All time constants are measured in optimizer generations."""
import math

from .base import FeatureProvider, feature


def reference_interval(context):
    # Reference scale, independent of how often the policy is called.
    return max(1, math.ceil(0.2 * context.es.model.t_wait_for_next_decrease))


def bounded(x):
    return x / (1.0 + abs(x))


class SpectralFeatures(FeatureProvider):
    """Track sorted positions, not eigenvector identities."""

    def __init__(self, requested_features):
        super().__init__(requested_features)
        self._track = any(name.startswith("eigen_growth_") for name in self.requested)
        self._gap = any(name.startswith("eigen_internal_") for name in self.requested)
        self._edge = any(name.startswith("eigen_boundary_") for name in self.requested)
        self.reset()

    def reset(self):
        self._ranks = (None, None)
        self._previous = [None] * 4
        self._growth = [0.0] * 4
        self._internal = [0.0, 0.0]
        self._boundary = [None, None]

    def update_after_tell(self):
        c = self.context
        if not c.projection_available:
            self.reset()
            return
        ranks = (c.k_plus, c.k_minus)
        if self._track:
            interval = reference_interval(c)
            beta = -math.expm1(-2.0 / interval)
        for side, k in enumerate(ranks):
            if self._track or self._gap:
                # Positive retained values are ascending, negative ones ascending
                # with the weakest contraction last. Only two positions matter.
                values = c.s_plus if side == 0 else c.s_minus
                first = second = 0.0
                for pos in range(2):
                    idx = 2 * side + pos
                    if pos >= k:
                        self._previous[idx] = None
                        self._growth[idx] = 0.0
                        continue
                    log_value = math.log(values[pos if side == 0 else -1 - pos])
                    strength = max(0.0, log_value if side == 0 else -log_value)
                    if pos == 0:
                        first = strength
                    else:
                        second = strength
                    if self._track:
                        old = self._previous[idx]
                        if self._ranks[side] != k or old is None:
                            self._growth[idx] = 0.0
                        else:
                            # Signed log growth per reference interval, tau = I/2.
                            rate = interval * (strength - old)
                            self._growth[idx] += beta * (rate - self._growth[idx])
                        self._previous[idx] = strength
                self._internal[side] = bounded(second - first) if k >= 2 else 0.0
            if self._edge:
                # Both values come from the same descending unprojected
                # spectrum. The common log(gamma_star) cancels.
                candidates = c.q_plus if side == 0 else c.q_minus
                if not k or not candidates:
                    self._boundary[side] = None
                    continue
                vals = c.eigenvalues_pre_projection
                left = k - 1 if side == 0 else c.n - k - 1
                raw_gap = math.log(vals[left]) - math.log(vals[left + 1])
                previous = self._boundary[side]
                if self._ranks != ranks or previous is None:
                    self._boundary[side] = raw_gap
                else:
                    self._boundary[side] = previous + (raw_gap - previous) / c.n
        self._ranks = ranks

    @feature()
    def eigen_growth_plus_min(self):
        return bounded(self._growth[0])

    @feature()
    def eigen_growth_minus_min(self):
        return bounded(self._growth[2])

    @feature()
    def eigen_growth_plus_second_min(self):
        return bounded(self._growth[1])

    @feature()
    def eigen_growth_minus_second_min(self):
        return bounded(self._growth[3])

    @feature()
    def eigen_internal_gap_plus(self):
        return self._internal[0]

    @feature()
    def eigen_internal_gap_minus(self):
        return self._internal[1]

    @feature()
    def eigen_boundary_gap_plus(self):
        return bounded(self._boundary[0] or 0.0)

    @feature()
    def eigen_boundary_gap_minus(self):
        return bounded(self._boundary[1] or 0.0)
