"""Training-only labels from the original dd-RCMA-ES complexity heuristic."""

import math

import numpy as np

from ..actions import ComplexityAction


def original_action(model, wait_since_increase: int) -> np.ndarray | None:
    """Recommend one feasible categorical action on the current PPO state.

    Evaluate the original VSModel rank rule on a private copy of its projected
    eigenvalues, translating multiplicative rank changes to signed unit changes.
    The caller supplies the number of decompositions since the last *applied*
    PPO increase, rather than using the uncontrolled original's own timer.
    """
    if model.eigenvalues_pre_projection is None:
        return None
    s = model.S.copy()
    if not np.all(np.isfinite(s)):
        return None
    ks, kl = model.kshort, model.klong
    kshort, klong = ks, kl
    beta = model.beta_cond
    wait = wait_since_increase

    # Same order, thresholds and rank caps as original VSModel.decompose.
    if model.flg_short_axis:
        if s[ks - 1] < 1.0 / beta:
            kshort = min(math.ceil(1.4 * ks), max(model.kmax // 2, model.kmax - klong))
            klong = min(klong, model.kmax - kshort)
            s[ks:kshort] = 1.0
            wait = 0
        elif wait > model.t_wait_for_next_decrease:
            kshort = int(np.count_nonzero(s < 1.0 / beta)) + 1
            s[kshort:ks] = 1.0
    if s[-kl] > beta:
        klong = min(math.ceil(1.4 * kl), model.kmax - kshort)
    elif wait > model.t_wait_for_next_decrease:
        klong = int(np.count_nonzero(s > beta)) + 1

    current = np.array([kl, ks])
    delta = np.sign(np.array([klong, kshort]) - current)
    # Map onto the existing action space, canonicalizing clipped changes to hold.
    feasible = ComplexityAction(model.kmax).apply(delta, kl, ks)
    return np.asarray(feasible, dtype=np.int64) - current + 1
