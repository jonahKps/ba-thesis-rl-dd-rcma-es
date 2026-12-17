"""Run with python -m unittest discover -s tests -p test_reward_scaling.py."""
import copy
from argparse import Namespace
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from ba_thesis_rl_dd_rcma_es.config import load_yaml_mapping
from ba_thesis_rl_dd_rcma_es.problem_sets import resolve_training_set
from ba_thesis_rl_dd_rcma_es.reward_references import case_key, reference_scales, training_cases
from ba_thesis_rl_dd_rcma_es.rewards import FitnessProgressReward


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(
            training_problems=resolve_training_set(load_yaml_mapping(
                Path(__file__).resolve().parents[1] / 'configs/problem_sets/training_set_v1.yaml')),
            dimension=80, max_evals=800000, target_fitness_gap=1e-12,
            disable_cold_start=False, validation_count=20,
            validation_seed=10000, validation_runs_per_problem=10,
        )
        self.cases = training_cases(self.args)
        self.reference = dict(version=1, max_evals=800000, target_fitness_gap=1e-12,
                              cold_start=True, seed=20000, runs_per_problem=50,
                              cases=[dict(**case, successes=50, total_evals=50 * (i + 1) * 10000)
                                     for i, case in enumerate(self.cases)])

    def test_coverage_and_equal_relative_improvement(self):
        self.assertEqual(len(self.cases), 18)
        scales = reference_scales(self.reference, self.args)
        gains = [scales[case_key(**case)] * 0.2 * (i + 1) * 10000 / 800000
                 for i, case in enumerate(self.cases)]
        np.testing.assert_allclose(gains, gains[0])
        self.assertAlmostEqual(gains[0], 0.2 * 95000 / 800000)

    def test_reject_bad_reference(self):
        for mutate in [lambda x: x['cases'].pop(),
                       lambda x: x['cases'].append(x['cases'][0]),
                       lambda x: x['cases'][0].update(successes=0),
                       lambda x: x.update(seed=10000),
                       lambda x: x.update(max_evals=400000),
                       lambda x: x.update(target_fitness_gap=1e-8),
                       lambda x: x.update(cold_start=False)]:
            ref = copy.deepcopy(self.reference)
            mutate(ref)
            with self.assertRaises(ValueError):
                reference_scales(ref, self.args)

    def test_legacy(self):
        self.assertEqual(reference_scales(None, self.args), {})

    def test_raw_reward_failure_and_slow_success(self):
        for scale in (0.4, 1., 3.2):
            tracker = FitnessProgressReward(1., 1e-12, 800000, 17)
            r1 = tracker.record_step(1e-6, 25000, 2, 2)
            r2 = tracker.record_step(1e-12, 50000, 2, 2)
            self.assertAlmostEqual(scale * (r1 + r2), scale * (1 - 50000 / 800000))
            tracker = FitnessProgressReward(1., 1e-12, 800000, 17)
            r1 = tracker.record_step(1e-6, 25000, 2, 2)
            r2 = tracker.record_failure(30000, 2, 2)
            self.assertAlmostEqual(scale * (r1 + r2), -scale)


@unittest.skipUnless(importlib.util.find_spec('gymnasium'), 'Gymnasium not installed')
class EnvironmentTests(unittest.TestCase):
    def trajectory(self, scale, *, cold_start=True, target=1e-12, fail=False):
        from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
        from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
        from ba_thesis_rl_dd_rcma_es.problems import Problem
        from unittest.mock import patch
        problem = Problem('rotated_cigar', 10, seed=123, k_f=2, condition_number=1e4)
        xmean, sigma = problem.get_initial_distribution()
        env = DdRcmaEnv(problem, problem.x_opt, xmean, sigma, select_feature_names(),
                        list(FEATURE_PROVIDERS), 3000, target_fitness_gap=target,
                        optimizer_kwargs={'flg_covariance_cold_start': cold_start},
                        resample_initial_distribution=False, action_interval_scale=0.2,
                        reward_scales={case_key(problem.name, problem.dim, problem.k_f,
                                                problem.condition_number): scale})
        np.random.seed(123)
        obs, reset_info = env.reset(seed=123)
        rewards, raw, observations, evals = [], [], [], []
        while True:
            if fail:
                with patch.object(env.es, 'onestep', side_effect=FloatingPointError('test')):
                    transition = env.step(np.array([1, 1]))
            else:
                transition = env.step(np.array([1, 1]))
            obs, reward, terminated, truncated, info = transition
            self.assertEqual(info['reward_scale'], scale)
            self.assertAlmostEqual(reward, info['reward_raw'] * scale)
            rewards.append(reward)
            raw.append(info['reward_raw'])
            observations.append(obs)
            evals.append(info['n_evals'])
            if terminated or truncated:
                break
        env.close()
        return np.array(rewards), np.array(raw), observations, evals, info, reset_info

    def test_identical_trajectories_and_scaled_returns(self):
        for cold, target, fail in [(True, 1e-12, False), (True, 1e20, False),
                                   (False, 1e-12, True)]:
            base = self.trajectory(1., cold_start=cold, target=target, fail=fail)
            scaled = self.trajectory(3., cold_start=cold, target=target, fail=fail)
            np.testing.assert_allclose(scaled[0], 3 * base[0])
            np.testing.assert_allclose(scaled[1], base[1])
            np.testing.assert_allclose(scaled[2], base[2])
            self.assertEqual(scaled[3], base[3])
            self.assertEqual(scaled[4]['success'], base[4]['success'])
            if fail:
                self.assertAlmostEqual(sum(scaled[0]), -3.)
            if target == 1e20:
                self.assertTrue(base[5]['terminated'])
                self.assertEqual(len(base[0]), 1)


if __name__ == '__main__':
    unittest.main()
