"""Regression checks for the fixed terminal/EMA/minimum-rank setup."""
import unittest

import numpy as np

from ba_thesis_rl_dd_rcma_es.actions import ComplexityAction
from ba_thesis_rl_dd_rcma_es.config import RUN_CONFIG_VERSION, require_current_run_config
from ba_thesis_rl_dd_rcma_es.features.context import ObservationContext
from ba_thesis_rl_dd_rcma_es.features.disregarded import DisregardedDirectionFeatures
from ba_thesis_rl_dd_rcma_es.rewards import FitnessProgressReward


class FixedTrainingDefaultsTests(unittest.TestCase):
    def test_terminal_reward(self):
        tracker = FitnessProgressReward(100., .01, 100)
        self.assertAlmostEqual(tracker.record_step(1., 10), -.1)
        self.assertAlmostEqual(tracker.record_step(.01, 20, episode_end=True), .9)
        tracker = FitnessProgressReward(100., .01, 100)
        self.assertAlmostEqual(tracker.record_step(1., 10), -.1)
        self.assertAlmostEqual(tracker.record_step(.1, 50, episode_end=True), .35)
        tracker = FitnessProgressReward(100., .01, 100)
        partial = tracker.record_step(1., 10)
        self.assertAlmostEqual(partial + tracker.record_failure(20), -1.)

    def test_active_complexity_bounds(self):
        actions = ComplexityAction(5)
        self.assertEqual(actions.apply([-1, -1], 1, 1), (1, 1))
        self.assertEqual(actions.apply([1, 1], 2, 2), (2, 2))
        self.assertEqual(actions.apply([1, -1], 2, 3), (3, 2))
        self.assertEqual(actions.candidate_counts(1, 1, 6), (1, 1))
        with self.assertRaises(ValueError):
            actions.apply([0, 0], 0, 1)
        with self.assertRaises(ValueError):
            ComplexityAction(1)

    def test_disregarded_ema_and_reset(self):
        provider = DisregardedDirectionFeatures([
            "disregarded_plus_first", "disregarded_minus_first",
        ])

        def update(iteration, kp, available, q_plus=1, strength=2.):
            context = ObservationContext(
                es=None, iteration=iteration, n=4, k_plus=kp, k_minus=1,
                q_plus=q_plus, q_minus=0, gamma_star=1.,
                eigenvalues_pre_projection=np.array([8., strength, strength, .5]),
                projection_available=available,
            )
            provider.set_context(context)
            provider.update_after_tell()
            return provider.disregarded_plus_first()

        self.assertEqual(update(1, 1, False), 0.)
        first = np.log(2.) / (1. + np.log(2.))
        second = np.log(4.) / (1. + np.log(4.))
        self.assertAlmostEqual(update(2, 1, True), first)
        self.assertAlmostEqual(update(3, 1, True, strength=4.), .75*first + .25*second)
        self.assertAlmostEqual(update(4, 2, True, strength=4.), second)
        self.assertEqual(update(5, 2, True, q_plus=0), 0.)

    def test_old_run_configs_are_rejected(self):
        with self.assertRaises(ValueError):
            require_current_run_config({})
        config = {"schema_version": RUN_CONFIG_VERSION}
        self.assertIs(require_current_run_config(config), config)


if __name__ == "__main__":
    unittest.main()
