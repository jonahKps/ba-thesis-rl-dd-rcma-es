"""Regression tests for the training-only terminal complexity objective."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.problems import Problem, structural_complexity_target
from ba_thesis_rl_dd_rcma_es.rewards import TerminalComplexityReward
from ba_thesis_rl_dd_rcma_es.rl.training_logger import TrainingLogger


class TerminalComplexityTests(unittest.TestCase):
    def test_targets(self):
        cases = (
            ("rotated_cigar", 4, 1e6, 17, (4, 1)),
            ("rotated_discus", 4, 1e6, 17, (1, 4)),
            ("rotated_cigar_discus", 8, 1e4, 17, (8, 8)),
            ("rotated_cigar_discus", 0, 1., 17, (1, 1)),
            ("rotated_cigar", 4, 1., 17, (1, 1)),
        )
        for name, k_f, condition, k_max, expected in cases:
            self.assertEqual(structural_complexity_target(name, k_f, condition, k_max), expected)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            structural_complexity_target("rotated_cigar_discus", 9, 1e6, 17)
        with self.assertRaisesRegex(ValueError, "No structural"):
            structural_complexity_target("rotated_rosenbrock", None, None, 17)

    def test_weighted_score_and_terminal_bonus(self):
        tracker = TerminalComplexityReward((4, 1), .02)
        self.assertEqual(tracker.mean_score, 0.)
        tracker.record_interval(4, 1, 0)
        self.assertEqual(tracker.bonus(episode_end=True), 0.)
        tracker.record_interval(3, 1, 100)  # score 1/2
        tracker.record_interval(5, 1, 300)  # same score, opposite deviation
        self.assertEqual(tracker.mean_score, .5)
        self.assertEqual(tracker.bonus(episode_end=False), 0.)
        tracker.record_interval(4, 1, 600)
        self.assertAlmostEqual(tracker.mean_score, .8)
        self.assertAlmostEqual(tracker.bonus(episode_end=True), .016)
        self.assertEqual(tracker.bonus(episode_end=True, numerical_failure=True), 0.)
        for alpha in (float("nan"), float("inf"), -.01):
            with self.assertRaises(ValueError):
                TerminalComplexityReward((4, 1), alpha)

    def make_env(self, alpha, budget=4000, interval=.2, factory=None, target=1e-12):
        problem = Problem("rotated_cigar", dim=20, seed=123, k_f=4, condition_number=1e6)
        xmean, sigma = problem.get_initial_distribution()
        return DdRcmaEnv(
            func=problem, x_opt=problem.x_opt, xmean0=xmean, sigma0=sigma,
            feature_names=select_feature_names(), provider_classes=list(FEATURE_PROVIDERS),
            max_evals=budget, target_fitness_gap=target, f_opt=problem.f_opt,
            resample_initial_distribution=False, action_interval_scale=interval,
            alpha_k=alpha, problem_factory=factory,
        )

    def trajectory(self, alpha, budget=4000, target=1e-12):
        env = self.make_env(alpha, budget, target=target)
        np.random.seed(123)
        obs, reset = env.reset(seed=123)
        rows = []
        for i in range(10000):
            action = [2, 1] if i < 3 else [1, 1]
            obs, reward, terminated, truncated, info = env.step(np.array(action))
            rows.append((obs.copy(), reward, terminated, truncated, info))
            if terminated or truncated:
                break
        else:
            self.fail("Episode did not finish.")
        env.close()
        return reset, rows

    def test_same_optimizer_trajectory_and_exact_terminal_bonus(self):
        # One budget-limited episode and one eventually successful episode.
        for budget, target, expect_success in ((4000, 1e-12, False),
                                               (100000, 1e-4, True)):
            with self.subTest(budget=budget, target=target):
                reset_base, base = self.trajectory(0., budget, target)
                reset, shaped = self.trajectory(.02, budget, target)
                self.assertGreater(reset["cold_start_evals"], 0)
                self.assertGreater(len(shaped), 1)
                self.assertEqual(reset_base, reset)
                self.assertEqual(len(base), len(shaped))
                weighted_score, active_evals = 0., 0
                for i, (old, new) in enumerate(zip(base, shaped)):
                    np.testing.assert_array_equal(old[0], new[0])
                    self.assertEqual(old[2:4], new[2:4])
                    info = new[4]
                    for key in ("n_evals", "step_n_evals", "cold_start_evals", "k_plus",
                                "k_minus", "success", "distance"):
                        self.assertEqual(old[4][key], info[key])
                    count = info["step_n_evals"]
                    d = abs(info["k_plus"] - 4) + abs(info["k_minus"] - 1)
                    weighted_score += count / (1 + d)
                    active_evals += count
                    expected = weighted_score / active_evals
                    self.assertAlmostEqual(info["mean_complexity_score"], expected)
                    bonus = .02 * expected if i == len(shaped) - 1 else 0.
                    self.assertAlmostEqual(info["complexity_bonus"], bonus)
                    self.assertAlmostEqual(new[1], old[1] + bonus)
                self.assertEqual(shaped[-1][4]["success"], expect_success)
                self.assertEqual(active_evals, shaped[-1][4]["n_evals"] - reset["cold_start_evals"])
                self.assertTrue(shaped[-1][2] or shaped[-1][3])

    def test_cold_start_only_has_no_bonus(self):
        _, base = self.trajectory(0., budget=35)
        reset, shaped = self.trajectory(.02, budget=35)
        self.assertTrue(reset["truncated"])
        self.assertEqual(len(shaped), 1)
        self.assertEqual(shaped[0][1], base[0][1])
        self.assertEqual(shaped[0][4]["step_n_evals"], 0)
        self.assertEqual(shaped[0][4]["mean_complexity_score"], 0.)
        self.assertEqual(shaped[0][4]["complexity_bonus"], 0.)

    def test_failure_and_per_episode_target_reset(self):
        problems = iter([
            Problem("rotated_cigar", 20, seed=123, k_f=4),
            Problem("rotated_discus", 20, seed=456, k_f=2),
        ])
        env = self.make_env(.02, factory=lambda: next(problems))
        np.random.seed(123)
        env.reset(seed=123)
        self.assertEqual(env.complexity_reward.target, (4, 1))
        _, _, terminated, truncated, _ = env.step(np.array([2, 1]))
        self.assertFalse(terminated or truncated)
        self.assertGreater(env.complexity_reward.n_evals, 0)
        with patch.object(env.es, "onestep", side_effect=FloatingPointError("test")):
            _, _, terminated, truncated, info = env.step(np.array([1, 1]))
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["success"])
        self.assertTrue(info["failure_reason"])
        self.assertEqual(info["complexity_bonus"], 0.)
        env.reset(seed=456)
        self.assertEqual(env.complexity_reward.target, (1, 2))
        self.assertEqual(env.complexity_reward.n_evals, 0)
        self.assertEqual(env.complexity_reward.mean_score, 0.)
        env.close()

    def test_logger_separates_base_return(self):
        logger = TrainingLogger(run_dir=".", feature_names=[], log_complexity_reward=True)
        logger.steps_writer = Mock()
        logger.episodes_writer = Mock()
        rows = [
            {"env_id": 0, "episode_id": 1, "n_evals": 100, "cold_start_evals": 20,
             "k_plus": 2, "k_minus": 1, "target_k_plus": 4, "target_k_minus": 1,
             "mean_complexity_score": 1/3, "complexity_bonus": 0.,
             "reward": -.01, "reward_ppo_used": -.01, "distance": 5.},
            {"env_id": 0, "episode_id": 1, "n_evals": 200, "cold_start_evals": 0,
             "k_plus": 3, "k_minus": 1, "target_k_plus": 4, "target_k_minus": 1,
             "mean_complexity_score": 23/54, "complexity_bonus": .01,
             "reward": .99, "reward_ppo_used": .99, "distance": 1.},
        ]
        logger._save_episode(0, rows, {"success": True})
        episode = logger.episodes_writer.writerow.call_args.args[0]
        self.assertAlmostEqual(episode["episode_return"], .98)
        self.assertAlmostEqual(episode["base_return"], .97)
        self.assertAlmostEqual(episode["complexity_bonus"], .01)
        self.assertAlmostEqual(episode["mean_complexity_score"], 23/54)
        baseline = TrainingLogger(run_dir=".", feature_names=[])
        self.assertNotIn("complexity_bonus", baseline.episode_columns)
        self.assertNotIn("complexity_bonus", baseline.step_columns)


if __name__ == "__main__":
    unittest.main()
