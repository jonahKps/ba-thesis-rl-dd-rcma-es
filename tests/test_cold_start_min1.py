"""Cold-start rank and accounting regressions."""
from argparse import Namespace
import unittest
from unittest.mock import Mock

import numpy as np

from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.optimizer.ddrcma_original import DdCma
from ba_thesis_rl_dd_rcma_es.problems import Problem
from ba_thesis_rl_dd_rcma_es.rl.training_logger import TrainingLogger
from ba_thesis_rl_dd_rcma_es.rl.validation import evaluate_ppo


class ColdStartMin1Tests(unittest.TestCase):
    def make_env(self, problem, budget=100000, cold=True):
        xmean, sigma = problem.get_initial_distribution()
        return DdRcmaEnv(
            func=problem, x_opt=problem.x_opt, xmean0=xmean, sigma0=sigma,
            feature_names=select_feature_names(), provider_classes=list(FEATURE_PROVIDERS),
            max_evals=budget, target_fitness_gap=1e-12, f_opt=problem.f_opt,
            optimizer_kwargs={"flg_covariance_cold_start": cold},
            resample_initial_distribution=False,
        )

    def test_matches_original_through_activation(self):
        for function in ("rotated_cigar", "rotated_discus", "rotated_cigar_discus"):
            with self.subTest(function=function):
                problem = Problem(id_func=function, dim=80, seed=10000,
                                  k_f=4, condition_number=1e6)
                env = self.make_env(problem)
                initial = []
                trace = []

                def observe_initial():
                    initial.append((env.es.model.klong, env.es.model.kshort,
                                    env.es.flg_c_update))
                    np.testing.assert_array_equal(env.es.model.S, np.ones(env.n))

                def observe_iteration(info, action):
                    trace.append((info["k_plus"], info["k_minus"], action))
                    self.assertIsNone(env.es.model.eigenvalues_pre_projection)

                np.random.seed(123)
                original = DdCma(func=problem, xmean0=env.xmean0.copy(),
                                 sigma0=env.sigma0.copy())
                while not original.flg_c_update and original.neval + original.lam <= env.max_evals:
                    original.onestep()
                    self.assertEqual((original.model.klong, original.model.kshort), (1, 1))

                np.random.seed(123)
                obs, info = env.reset(seed=123, on_iteration=observe_iteration,
                                       on_initial=observe_initial)
                self.assertFalse(info["terminated"] or info["truncated"])
                self.assertTrue(original.flg_c_update and env.es.flg_c_update)
                self.assertEqual(initial, [(1, 1, False)])
                self.assertEqual(len(trace), original.t)
                self.assertTrue(all(row == (1, 1, None) for row in trace))
                self.assertEqual(info["cold_start_evals"], original.neval)
                self.assertEqual(info["cold_start_iterations"], original.t)
                for name in ("xmean", "D", "pc", "pdc", "sigma", "arf", "arx"):
                    np.testing.assert_allclose(getattr(env.es, name), getattr(original, name),
                                               rtol=1e-13, atol=1e-13)
                for name in ("S", "V", "cone", "cmu", "cc", "t_wait_for_next_decrease"):
                    np.testing.assert_allclose(getattr(env.es.model, name),
                                               getattr(original.model, name),
                                               rtol=1e-13, atol=1e-13)
                features = dict(zip(select_feature_names(), obs))
                self.assertEqual(features["k_plus_adaptation_progress"], 0.0)
                self.assertEqual(features["k_minus_adaptation_progress"], 0.0)
                self.assertEqual(features["disregarded_plus_first"], 0.0)
                self.assertEqual(features["disregarded_minus_first"], 0.0)

                _, reward, terminated, truncated, first = env.step(np.array([2, 1]))
                self.assertFalse(terminated or truncated)
                self.assertEqual((first["k_plus"], first["k_minus"]), (2, 1))
                self.assertEqual(first["cold_start_evals"], original.neval)
                self.assertAlmostEqual(reward, -first["n_evals"] / env.max_evals)
                self.assertIsNotNone(env.es.model.eigenvalues_pre_projection)
                _, _, _, _, second = env.step(np.array([1, 1]))
                self.assertEqual(second["cold_start_evals"], 0)
                env.close()

    def test_budget_exhausted_in_cold_start(self):
        problem = Problem(id_func="sphere", dim=20, seed=123)
        env = self.make_env(problem, budget=35)
        np.random.seed(123)
        _, reset = env.reset()
        self.assertTrue(reset["truncated"])
        self.assertFalse(env.es.flg_c_update)
        _, _, terminated, truncated, info = env.step(np.array([2, 2]))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertIsNone(info["action"])
        self.assertEqual((info["k_plus"], info["k_minus"]), (1, 1))
        self.assertEqual(info["step_n_evals"], 0)
        self.assertEqual(info["cold_start_evals"], reset["n_evals"])
        env.close()

    def test_disabled_cold_start(self):
        env = self.make_env(Problem(id_func="sphere", dim=20, seed=123), cold=False)
        _, info = env.reset()
        self.assertEqual(info["cold_start_evals"], 0)
        self.assertEqual((env.es.model.klong, env.es.model.kshort), (1, 1))
        self.assertTrue(env.es.flg_c_update)
        env.close()

    def test_validation_counts_cold_start_at_min1(self):
        problem = Problem(id_func="sphere", dim=20, seed=123)
        xmean, sigma = problem.get_initial_distribution()
        hold = Mock()
        hold.predict.return_value = (np.array([1, 1]), None)
        for budget in (35, 4000):
            with self.subTest(budget=budget):
                args = Namespace(max_evals=budget, target_fitness_gap=1e-12,
                                 target_fitness_ratio=1e-12,
                                 action_interval_scale=.2, disable_cold_start=False)
                np.random.seed(123)
                result = evaluate_ppo(args, hold, problem, xmean, sigma,
                                      select_feature_names(), list(FEATURE_PROVIDERS))
                self.assertEqual(result["mean_k_plus"], 1.0)
                self.assertEqual(result["mean_k_minus"], 1.0)

    def test_logger_weights_prefix_separately_from_first_action(self):
        logger = TrainingLogger(run_dir=".", feature_names=[])
        logger.steps_writer = Mock()
        logger.episodes_writer = Mock()
        rows = [
            {"episode_id": 1, "n_evals": 120, "cold_start_evals": 100,
             "k_plus": 3, "k_minus": 2, "reward": -.12, "reward_ppo_used": -.12,
             "distance": 5.},
            {"episode_id": 1, "n_evals": 160, "cold_start_evals": 0,
             "k_plus": 4, "k_minus": 1, "reward": .9, "reward_ppo_used": .9,
             "distance": 1.},
        ]
        logger._save_episode(0, rows, {"success": True})
        result = logger.episodes_writer.writerow.call_args.args[0]
        self.assertAlmostEqual(result["mean_k_plus"], 2.0)
        self.assertAlmostEqual(result["mean_k_minus"], 1.125)


if __name__ == "__main__":
    unittest.main()
