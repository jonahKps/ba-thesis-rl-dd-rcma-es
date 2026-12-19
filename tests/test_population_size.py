"""Population scale, optimizer ranks, and matched validation regression tests."""

from argparse import Namespace
import unittest
from unittest.mock import Mock

import numpy as np

from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.optimizer.ddrcma_controlled import DdCma as Controlled
from ba_thesis_rl_dd_rcma_es.optimizer.ddrcma_original import DdCma as Original
from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size, resolve_population_size_scale
from ba_thesis_rl_dd_rcma_es.problems import Problem
from ba_thesis_rl_dd_rcma_es.rl.validation import evaluate_original, evaluate_ppo


class PopulationSizeTests(unittest.TestCase):
    def test_scale_and_rounding(self):
        self.assertEqual(population_size(80), 17)
        self.assertEqual(population_size(80, 1.5), 26)
        self.assertEqual(population_size(80, 2.), 34)
        self.assertEqual(population_size(160, 1.5), 29)
        for scale in (0., -1., float("nan"), float("inf"), .01):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                population_size(80, scale)

    def test_saved_and_override(self):
        self.assertEqual(resolve_population_size_scale({"optimizer": {}}), 1.)
        config = {"optimizer": {"population_size_scale": 1.5, "population_size": 26}}
        self.assertEqual(resolve_population_size_scale(config), 1.5)
        self.assertEqual(resolve_population_size_scale(config, 1.), 1.)
        self.assertEqual(population_size(160, resolve_population_size_scale(config)), 29)

    def test_default_does_not_change_optimizer(self):
        problem = Problem("rotated_cigar", 80, seed=123, k_f=4)
        xmean, sigma = problem.get_initial_distribution()
        for cls in (Original, Controlled):
            with self.subTest(cls=cls.__name__):
                states = []
                for kwargs in ({}, {"lam": population_size(80, 1.0)}):
                    np.random.seed(123)
                    es = cls(func=problem, xmean0=xmean.copy(), sigma0=sigma.copy(), **kwargs)
                    for _ in range(20):
                        es.onestep()
                    states.append(es)
                a, b = states
                for name in ("lam", "t", "neval", "xmean", "D", "sigma", "arf", "arx", "pc"):
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
                for name in ("kmax", "S", "V", "cone", "cmu", "t_wait_for_next_decrease"):
                    np.testing.assert_array_equal(getattr(a.model, name), getattr(b.model, name))

    def test_scaled_environment_and_reward_target(self):
        problem = Problem("rotated_cigar_discus", 80, seed=123, k_f=9)
        xmean, sigma = problem.get_initial_distribution()
        names = select_feature_names()
        lam = population_size(80, 1.5)
        env = DdRcmaEnv(
            func=problem, x_opt=problem.x_opt, xmean0=xmean, sigma0=sigma,
            feature_names=names, provider_classes=list(FEATURE_PROVIDERS),
            max_evals=4000, target_fitness_gap=1e-12, f_opt=problem.f_opt,
            optimizer_kwargs={"lam": lam, "flg_covariance_cold_start": False},
            action_interval_scale=0.0, alpha_k=.05, resample_initial_distribution=False,
        )
        try:
            obs, _ = env.reset(seed=123)
            self.assertEqual(env.es.lam, 26)
            self.assertEqual(env.es.model.kmax, 26)
            self.assertEqual(env.actions.k_max, 26)
            self.assertEqual(env.complexity_reward.target, (9, 9))
            index = names.index("complexity_budget")
            self.assertAlmostEqual(float(obs[index]), 24/26, places=6)
            original = Original(func=problem, xmean0=xmean.copy(), sigma0=sigma.copy(), lam=lam)
            default = Original(func=problem, xmean0=xmean.copy(), sigma0=sigma.copy())
            self.assertGreater(original.model.cmu / original.model.cone,
                               default.model.cmu / default.model.cone)
            self.assertEqual(original.model.kmax, env.es.model.kmax)
            _, _, _, _, info = env.step(np.array([2, 2]))
            self.assertEqual(info["step_n_evals"], lam)
        finally:
            env.close()

    def test_validation_both_use_scaled_population(self):
        problem = Problem("sphere", 80, seed=123)
        xmean, sigma = problem.get_initial_distribution()
        hold = Mock()
        hold.predict.return_value = (np.array([1, 1]), None)
        for scale, expected in ((1., 289), (1.5, 286)):
            args = Namespace(max_evals=300, target_fitness_gap=1e-12,
                             target_fitness_ratio=1e-12, action_interval_scale=0.2,
                             disable_cold_start=False, population_size_scale=scale)
            np.random.seed(123)
            original = evaluate_original(args, problem, xmean, sigma)
            np.random.seed(123)
            ppo = evaluate_ppo(args, hold, problem, xmean, sigma,
                               select_feature_names(), list(FEATURE_PROVIDERS))
            self.assertFalse(original["success"])
            self.assertFalse(ppo["success"])
            self.assertEqual(original["n_evals"], expected)
            self.assertEqual(ppo["n_evals"], expected)
