"""Rank-diversity sets and parameterized ellipsoid Cigar-Discus regressions."""
import math
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from ba_thesis_rl_dd_rcma_es.config import load_yaml_mapping
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.optimizer.population import population_size
from ba_thesis_rl_dd_rcma_es.problem_sets import (
    resolve_evaluation_set, resolve_training_set, sample_training_problem,
)
from ba_thesis_rl_dd_rcma_es.problems import (
    Problem, random_axes, resolve_problem_parameters, structural_complexity_target,
)

ROOT = Path(__file__).resolve().parents[1]


class MixedTrainingSetTests(unittest.TestCase):
    def test_legacy_ellipsoid_default(self):
        # Check against the exact previous objective and RNG sequence.
        for dim in (80, 160):
            seed = 123
            k = int(math.log(dim))
            rng = np.random.default_rng(seed)
            axes = random_axes(dim, 2 * k, rng)
            x0 = 3.0 * rng.standard_normal(dim)
            diagonal = np.logspace(0, 1, dim, base=1e2)
            axis_scales = np.array([10**(-1)] * k + [10**1] * k)
            problem = Problem("ellipsoid_cigar_discus", dim, seed=seed)
            explicit = Problem("ellipsoid_cigar_discus", dim, seed=seed,
                               k_f=k, condition_number=1e4)
            self.assertEqual((problem.k_f, problem.condition_number), (k, 1e4))
            np.testing.assert_array_equal(problem.x0, x0)
            np.testing.assert_array_equal(problem.sigma0, np.ones(dim))
            x = rng.standard_normal((10, dim))
            y = x * diagonal
            expected = np.sum(y**2, axis=1) + np.dot(
                np.dot(y, axes.T)**2, axis_scales**2 - 1.)
            np.testing.assert_array_equal(problem(x), expected)
            np.testing.assert_array_equal(explicit(x), expected)
            np.testing.assert_array_equal(problem.x0, explicit.x0)

    def test_rotated_spectrum_before_diagonal_scaling(self):
        for k, cond in product((1, 2, 4, 6, 8), (1e4, 1e6, 1e8)):
            problem = Problem("ellipsoid_cigar_discus", 80, seed=123,
                              k_f=k, condition_number=cond)
            axes = problem.func.keywords["axes"]
            diagonal = problem.func.keywords["coordinate_scales"]
            scales = problem.func.keywords["axis_scales"]
            np.testing.assert_allclose(axes @ axes.T, np.eye(2*k), atol=1e-12)
            self.assertEqual(diagonal[0], 1.)
            self.assertEqual(diagonal[-1], 100.)
            # Evaluate in unscaled coordinates, so only the rotated form remains.
            np.testing.assert_allclose(problem(axes / diagonal), scales**2, rtol=1e-8)
            self.assertAlmostEqual(max(scales**2) / min(scales**2) / cond, 1.)
            self.assertEqual(structural_complexity_target(problem.name, k, cond, 21), (k, k))

    def test_bounds_and_no_correlation(self):
        get = resolve_problem_parameters
        for k, cond in ((41, 1e4), (-1, 1e4), (0, 1e4), (4, .9), (4, float("inf"))):
            with self.subTest(k=k, cond=cond), self.assertRaises(ValueError):
                get("ellipsoid_cigar_discus", 80, k, cond)
        self.assertEqual(get("ellipsoid_cigar_discus", 80, 0, None), (0, 1.))
        self.assertEqual(structural_complexity_target("ellipsoid_cigar_discus", 4, 1., 21), (1, 1))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            structural_complexity_target("ellipsoid_cigar_discus", 11, 1e4, 21)

    def test_training_grids_and_sampling(self):
        sets = []
        for version, count in ((2, 45), (3, 60), (4, 60)):
            cfg = load_yaml_mapping(ROOT / f"configs/problem_sets/training_mixed_v{version}.yaml")
            resolved = resolve_training_set(cfg, 80)
            groups = resolved["problems"]
            self.assertEqual(sum(len(g["k_f"]) * len(g["condition_number"]) for g in groups), count)
            for group in groups:
                self.assertEqual(group["k_f"], [1, 2, 4, 6, 8])
                self.assertEqual(group["condition_number"], [1e4, 1e6, 1e8])
                for k, cond in product(group["k_f"], group["condition_number"]):
                    target = structural_complexity_target(group["function"], k, cond, 21)
                    self.assertLessEqual(sum(target), 21)
            # All combinations are sampled, and the draw is reproducible.
            found = set()
            for seed in range(1500):
                sample = sample_training_problem(resolved, seed)
                self.assertEqual(sample, sample_training_problem(resolved, seed))
                found.add(tuple(sample[key] for key in ("function", "k_f", "condition_number")))
            self.assertEqual(len(found), count)
            sets.append(groups)
        self.assertEqual([g["weight"] for g in sets[0]], [1, 1, 1])
        self.assertIn([g["weight"] for g in sets[1]], ([1, 1, 1, 1], [2, 2, 2, 1]))
        self.assertEqual([g["weight"] for g in sets[2]], [2, 2, 2, 1])
        self.assertEqual(sets[1][-1]["function"], "ellipsoid_cigar_discus")

    def test_ellipsoid_reward_for_sampled_episode(self):
        p = Problem("ellipsoid_cigar_discus", 80, seed=123, k_f=6, condition_number=1e6)
        x, sigma = p.get_initial_distribution()
        env = DdRcmaEnv(
            func=p, x_opt=p.x_opt, xmean0=x, sigma0=sigma,
            feature_names=select_feature_names(), provider_classes=list(FEATURE_PROVIDERS),
            max_evals=4000, target_fitness_gap=1e-12, f_opt=p.f_opt,
            optimizer_kwargs={"lam": population_size(80, 1.25)},
            resample_initial_distribution=False, action_interval_scale=.2,
            alpha_k=.05,
        )
        try:
            np.random.seed(123)
            _, _ = env.reset(seed=123)
            self.assertEqual(env.complexity_reward.target, (6, 6))
            _, _, _, _, info = env.step(np.array([1, 1]))
            self.assertEqual((info["target_k_plus"], info["target_k_minus"]), (6, 6))
            self.assertTrue(np.isfinite(info["mean_complexity_score"]))
        finally:
            env.close()

    def test_parameterized_evaluation_grid(self):
        cases = resolve_evaluation_set({"dimension": 80, "problems": [
            {"function": "ellipsoid_cigar_discus", "k_f": [1, 4, 8],
             "condition_number": [1e4, 1e6]},
        ]})
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({(c["k_f"], c["condition_number"]) for c in cases}), 6)


if __name__ == "__main__":
    unittest.main()
