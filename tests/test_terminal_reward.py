"""Regression tests for the optional terminal-progress payout."""
import unittest

from ba_thesis_rl_dd_rcma_es.rewards import FitnessProgressReward


class TerminalRewardTests(unittest.TestCase):
    def trackers(self, alpha=0.0):
        return [FitnessProgressReward(100., 1e-8, 103, 8, alpha, mode)
                for mode in ("additive", "terminal")]

    def test_success_and_budget_exhaustion(self):
        # The budget is not a multiple of the generation size (10).
        for final_gap, final_evals in [(1e-9, 30), (1e-3, 100)]:
            for alpha in (0.0, 0.25):
                with self.subTest(final_gap=final_gap, alpha=alpha):
                    a, t = self.trackers(alpha)
                    ra, rt = [], []
                    for gap, n, kp, km, done in [(1., 10, 0, 0, False),
                                                (1e-2, 20, 1, 1, False),
                                                (final_gap, final_evals, 2, 1, True)]:
                        ra.append(a.record_step(gap, n, kp, km, episode_end=done))
                        rt.append(t.record_step(gap, n, kp, km, episode_end=done))
                    self.assertAlmostEqual(rt[0], -10/103)
                    self.assertAlmostEqual(rt[1], -10/103*(1+alpha*2/8))
                    self.assertAlmostEqual(sum(ra), sum(rt))
                    self.assertAlmostEqual(a.progress, t.progress)
                    # Scaling a full episode by a fixed positive factor preserves equality.
                    self.assertAlmostEqual(sum(x*4.053 for x in ra), sum(x*4.053 for x in rt))

    def test_failure_revokes_progress_only_when_already_paid(self):
        for alpha in (0.0, 0.25):
            a, t = self.trackers(alpha)
            ra = a.record_step(1e-3, 10, 0, 0)
            rt = t.record_step(1e-3, 10, 0, 0)
            ra += a.record_failure(20, 1, 1)
            rt += t.record_failure(20, 1, 1)
            self.assertAlmostEqual(ra, rt)
            self.assertAlmostEqual(rt, -20/103-alpha*10/103*2/8-83/103*(1+alpha))
            self.assertEqual(t.progress, 0.)

    def test_terminal_in_first_generation(self):
        for gap in (1e-9, 1.):
            a, t = self.trackers()
            self.assertAlmostEqual(a.record_step(gap, 10, 0, 0, episode_end=True),
                                   t.record_step(gap, 10, 0, 0, episode_end=True))

    def test_default_unchanged(self):
        default = FitnessProgressReward(100., 1e-8, 103, 8)
        explicit, _ = self.trackers()
        self.assertEqual(default.record_step(1., 10, 0, 0),
                         explicit.record_step(1., 10, 0, 0))
        self.assertEqual(default.record_failure(20, 0, 0),
                         explicit.record_failure(20, 0, 0))

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            FitnessProgressReward(100., 1e-8, 103, 8, reward_mode="invalid")


if __name__ == "__main__":
    unittest.main()
