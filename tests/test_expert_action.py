"""Original-action targets, feasibility, and read-only environment integration."""
import unittest
from types import SimpleNamespace

import numpy as np

from ba_thesis_rl_dd_rcma_es.actions import ComplexityAction
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.problems import Problem
from ba_thesis_rl_dd_rcma_es.rl.expert import original_action


def state(kl=2, ks=2, kmax=6, s=None):
    return SimpleNamespace(
        S=np.asarray(s if s is not None else [.5, .8, 1, 1, 1, 1, 2, 4], dtype=float),
        eigenvalues_pre_projection=np.ones(8),
        klong=kl, kshort=ks, kmax=kmax, beta_cond=6.,
        flg_short_axis=True, t_wait_for_next_decrease=100.,
    )


class OriginalActionTests(unittest.TestCase):
    def test_wait_and_decrease(self):
        m = state()
        np.testing.assert_array_equal(original_action(m, 100), [1, 1])
        np.testing.assert_array_equal(original_action(m, 101), [0, 0])
        m.eigenvalues_pre_projection = None
        self.assertIsNone(original_action(m, 101))

    def test_increases_and_no_mutation(self):
        m = state(s=[.02, .1, 1, 1, 1, 1, 7, 8])
        before = m.S.copy()
        np.testing.assert_array_equal(original_action(m, 0), [2, 2])
        np.testing.assert_array_equal(m.S, before)
        self.assertEqual((m.klong, m.kshort), (2, 2))

    def test_budget_and_minimum(self):
        m = state(kl=2, ks=2, kmax=4, s=[.02, .1, 1, 1, 1, 1, 7, 8])
        np.testing.assert_array_equal(original_action(m, 1000), [1, 1])
        m = state(kl=1, ks=1, kmax=3)
        np.testing.assert_array_equal(original_action(m, 1000), [1, 1])
        # At capacity, canonicalize the original's requested rank transfer.
        m = state(kl=3, ks=1, kmax=4, s=[.02, 1, 1, 1, 1, 2, 4, 8])
        a = original_action(m, 0)
        np.testing.assert_array_equal(a, [0, 2])
        self.assertEqual(ComplexityAction(4).apply(a - 1, 3, 1), (2, 2))

    def make_env(self, guidance, budget=100000):
        p = Problem("rotated_cigar", 80, seed=123, k_f=4)
        x, sigma = p.get_initial_distribution()
        return DdRcmaEnv(
            func=p, x_opt=p.x_opt, xmean0=x, sigma0=sigma,
            feature_names=select_feature_names(), provider_classes=list(FEATURE_PROVIDERS),
            max_evals=budget, target_fitness_gap=1e-12,
            resample_initial_distribution=False, action_interval_scale=.02,
            alpha_k=.05, expert_guidance=guidance,
        )

    def test_teacher_does_not_change_trajectory_or_reward(self):
        results = []
        for guidance in (False, True):
            env = self.make_env(guidance)
            try:
                np.random.seed(123)
                obs, info = env.reset(seed=123)
                trajectory = []
                for action in ([2, 1], [1, 2], [1, 1], [0, 1]):
                    expected = original_action(
                        env.es.model, env.es.model.t_wait - env._expert_last_increase_wait
                    ) if guidance else None
                    obs, reward, done, truncated, info = env.step(np.array(action))
                    if guidance:
                        np.testing.assert_array_equal(info["expert_action"], expected)
                    else:
                        self.assertNotIn("expert_action", info)
                    trajectory.append((obs.copy(), reward, env.es.xmean.copy(), env.es.model.S.copy()))
                    self.assertFalse(done or truncated)
                results.append(trajectory)
            finally:
                env.close()
        for a, b in zip(*results):
            for lhs, rhs in zip(a, b):
                np.testing.assert_array_equal(lhs, rhs)

    def test_cold_start_terminal_has_no_label(self):
        env = self.make_env(True, budget=35)
        try:
            np.random.seed(123)
            _, reset_info = env.reset(seed=123)
            self.assertTrue(reset_info["truncated"])
            _, _, _, truncated, info = env.step(np.array([2, 2]))
            self.assertTrue(truncated)
            self.assertIsNone(info["expert_action"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
