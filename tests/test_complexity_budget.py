"""Regression checks for the remaining model-complexity budget (F16)."""

from types import SimpleNamespace
import unittest

import numpy as np

from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.features.complexity import ComplexityBudgetFeatures
from ba_thesis_rl_dd_rcma_es.features.context import ObservationContext
from ba_thesis_rl_dd_rcma_es.problems import Problem


class ComplexityBudgetTests(unittest.TestCase):
    def get_budget(self, k_max, k_plus, k_minus):
        provider = ComplexityBudgetFeatures(["complexity_budget"])
        provider.set_context(ObservationContext(
            es=SimpleNamespace(model=SimpleNamespace(kmax=k_max)),
            iteration=0, n=80, k_plus=k_plus, k_minus=k_minus,
        ))
        return provider.complexity_budget()

    def test_budget_values(self):
        for k_max, k_plus, k_minus, expected in (
            (17, 1, 1, 15/17),
            (17, 4, 1, 12/17),
            (17, 8, 8, 1/17),
            (17, 9, 8, 0.0),
            (2, 1, 1, 0.0),
            (26, 4, 1, 21/26),
        ):
            with self.subTest(k_max=k_max, k_plus=k_plus, k_minus=k_minus):
                self.assertAlmostEqual(self.get_budget(k_max, k_plus, k_minus), expected)
        for ranks in ((1, 1, 1), (17, 0, 1), (17, 9, 9)):
            with self.assertRaises(ValueError):
                self.get_budget(*ranks)

    def test_feature_order_and_ablation(self):
        names = select_feature_names()
        previous = select_feature_names(disabled_groups=("complexity_budget",))
        self.assertEqual(len(previous), 15)
        self.assertEqual(names, previous + ["complexity_budget"])
        self.assertEqual(select_feature_names(saved_features=previous), previous)

    def test_observation_only_change(self):
        problem = Problem(id_func="rotated_cigar", dim=20, seed=123,
                          k_f=4, condition_number=1e6)
        xmean, sigma = problem.get_initial_distribution()

        def trajectory(names, lam):
            env = DdRcmaEnv(
                func=problem, x_opt=problem.x_opt, xmean0=xmean, sigma0=sigma,
                feature_names=names, provider_classes=list(FEATURE_PROVIDERS),
                max_evals=100000, target_fitness_gap=1e-12, f_opt=problem.f_opt,
                optimizer_kwargs={"lam": lam},
                resample_initial_distribution=False, action_interval_scale=0.2,
            )
            np.random.seed(123)
            obs, info = env.reset(seed=123)
            self.assertFalse(info["terminated"] or info["truncated"])
            rows = [(obs, (1, 1), info["n_evals"], None)]
            k_max = env.es.model.kmax
            self.assertEqual(k_max, min(lam, problem.dim - 1))
            for action in ([2, 1], [2, 2], [0, 1], [1, 1]):
                obs, reward, terminated, truncated, info = env.step(np.array(action))
                self.assertFalse(terminated or truncated)
                rows.append((obs, (info["k_plus"], info["k_minus"]), info["n_evals"], reward))
            env.close()
            return k_max, rows

        names = select_feature_names()
        for lam in (12, 24):
            with self.subTest(lam=lam):
                k_max, with_budget = trajectory(names, lam)
                _, without_budget = trajectory(names[:-1], lam)
                self.assertEqual([row[1] for row in with_budget],
                                 [(1, 1), (2, 1), (3, 2), (2, 2), (2, 2)])
                for (obs, ranks, evals, reward), (old_obs, old_ranks, old_evals, old_reward) in zip(with_budget, without_budget):
                    np.testing.assert_array_equal(obs[:-1], old_obs)
                    self.assertAlmostEqual(float(obs[-1]), (k_max - sum(ranks)) / k_max)
                    self.assertEqual((ranks, evals, reward), (old_ranks, old_evals, old_reward))


if __name__ == "__main__":
    unittest.main()
