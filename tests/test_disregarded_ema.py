"""Regression tests for optional F14/F15 smoothing."""
import unittest

import numpy as np

from ba_thesis_rl_dd_rcma_es.features.context import ObservationContext
from ba_thesis_rl_dd_rcma_es.features.disregarded import DisregardedDirectionFeatures
from ba_thesis_rl_dd_rcma_es.features.observation_getter import ObservationGetter


NAMES = ["disregarded_plus_first", "disregarded_minus_first"]


def context(t, kp=1, km=1, plus=.2, minus=.3, mode="ema", available=True, q=(1, 1), n=80):
    # Construct a sorted spectrum whose first disregarded strengths are known.
    eig = np.ones(n)
    eig[:kp] = 10.0
    eig[-km:] = .01
    eig[kp] = np.exp(plus / (1 - plus))
    eig[n-km-1] = np.exp(-minus / (1 - minus))
    return ObservationContext(es=None, iteration=t, n=n, k_plus=kp, k_minus=km,
                              eigenvalues_pre_projection=eig, gamma_star=1.,
                              q_plus=q[0], q_minus=q[1],
                              disregarded_smoothing=mode, projection_available=available)


class DisregardedEmaTests(unittest.TestCase):
    def getter(self, names=NAMES):
        return ObservationGetter(names, [DisregardedDirectionFeatures])

    def test_ema_updates_per_iteration_not_per_read(self):
        g = self.getter()
        g.reset(context(0, available=False))
        np.testing.assert_array_equal(g.get(), [0., 0.])
        g.update_after_tell(context(1))
        np.testing.assert_allclose(g.get(), [.2, .3])
        g.update_after_tell(context(2, plus=.4, minus=.1))
        g.update_after_tell(context(3, plus=.4, minus=.1))
        expected = np.array([.4, .1]) + (np.array([.2, .3]) - [.4, .1]) * (79/80)**2
        np.testing.assert_allclose(g.get(), expected, rtol=1e-6)
        np.testing.assert_array_equal(g.get(), g.get())

    def test_rank_change_resets_both_and_episode_reset(self):
        g = self.getter()
        g.reset(context(0))
        g.update_after_tell(context(1))
        g.update_after_tell(context(2, kp=2, plus=.4, minus=.1))
        np.testing.assert_allclose(g.get(), [.4, .1])
        g.update_after_tell(context(3, kp=2, km=2, plus=.1, minus=.2))
        np.testing.assert_allclose(g.get(), [.1, .2])
        g.reset(context(0, available=False))
        np.testing.assert_array_equal(g.get(), [0, 0])
        g.update_after_tell(context(1, plus=.3, minus=.4))
        np.testing.assert_allclose(g.get(), [.3, .4])

    def test_no_candidate_clears_history(self):
        g = self.getter()
        g.reset(context(0))
        g.update_after_tell(context(1))
        g.update_after_tell(context(2, q=(0, 1), minus=.1))
        np.testing.assert_allclose(g.get(), [0, .3*79/80+.1/80])
        g.update_after_tell(context(3, q=(1, 1), plus=.4))
        self.assertAlmostEqual(float(g.get()[0]), .4)

    def test_raw_default_unchanged_and_legacy_names(self):
        g = self.getter(["discarded_plus_first", "discarded_minus_first"])
        c = context(0, mode="instantaneous")
        g.reset(c)
        np.testing.assert_allclose(g.get(), [.2, .3])
        g.update_after_tell(context(1, mode="instantaneous", plus=.4, minus=.1))
        np.testing.assert_allclose(g.get(), [.4, .1])

    def test_dimension_scaling(self):
        g = self.getter()
        g.reset(context(0, n=160))
        g.update_after_tell(context(1, n=160))
        g.update_after_tell(context(2, n=160, plus=.4))
        self.assertAlmostEqual(float(g.get()[0]), .2 + .2/160)

    def test_missing_projection_does_not_seed_ema(self):
        g = self.getter()
        g.reset(context(0, available=False))
        for t in range(1, 10):
            g.update_after_tell(context(t, available=False))
            np.testing.assert_array_equal(g.get(), [0, 0])
        g.update_after_tell(context(10, plus=.4, minus=.1))
        np.testing.assert_allclose(g.get(), [.4, .1])


if __name__ == "__main__":
    unittest.main()
