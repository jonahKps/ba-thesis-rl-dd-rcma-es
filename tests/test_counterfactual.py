"""Tests of branching using the real optimizer; no trained PPO needed."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_counterfactual import branch, feasible_actions, ranks, summarize
from ba_thesis_rl_dd_rcma_es.envs.ddrcma_env import DdRcmaEnv
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.problems import Problem


class CounterfactualTests(unittest.TestCase):
    def make_env(self, smoothing):
        np.random.seed(12)
        p = Problem("rotated_cigar", 80, seed=12, k_f=4, condition_number=1e6)
        x, sigma = p.get_initial_distribution()
        e = DdRcmaEnv(func=p, x_opt=p.x_opt, xmean0=x, sigma0=sigma,
                      feature_names=select_feature_names(), provider_classes=list(FEATURE_PROVIDERS),
                      max_evals=800000, target_fitness_gap=1e-12, min_complexity=1,
                      reward_mode="terminal", disregarded_smoothing=smoothing,
                      action_interval_scale=0.2, resample_initial_distribution=False)
        self.addCleanup(e.close)
        e.reset(seed=12)
        return e

    def test_branch_isolation_and_repeatability(self):
        for smoothing in ("instantaneous", "ema"):
            with self.subTest(smoothing=smoothing):
                e = self.make_env(smoothing)
                for _ in range(3):
                    e.step(np.array([2, 1]))
                self.assertEqual(ranks(e), (4, 1))
                state = np.random.get_state()
                before = (e.es.neval, e.es.xmean.copy(), e.es.model.S.copy(), e.observation_getter.get().copy())
                rows = []
                for name, action, after in feasible_actions(e, 0):
                    a = branch(e, action, after, state, [20, 80, 120], "none")
                    b = branch(e, action, after, state, [20, 80, 120], "none")
                    self.assertEqual(a, b)
                    self.assertEqual([r['fe_used'] for r in a], [20*e.es.lam, 80*e.es.lam, 120*e.es.lam])
                    self.assertEqual(e.es.neval, before[0])
                    np.testing.assert_array_equal(e.es.xmean, before[1])
                    np.testing.assert_array_equal(e.es.model.S, before[2])
                    np.testing.assert_array_equal(e.observation_getter.get(), before[3])
                    self.assertEqual(ranks(e), (4, 1))
                    current = np.random.get_state()
                    self.assertEqual(current[0], state[0])
                    np.testing.assert_array_equal(current[1], state[1])
                    self.assertEqual(current[2:], state[2:])
                    rows.extend(dict(r, seed=12, decision=3, replicate=0, k_plus=4, k_minus=1, action=name) for r in a)
                self.assertEqual(len(summarize(rows)), 6)

    def test_hold_matches_environment_step(self):
        e = self.make_env("ema")
        for _ in range(3):
            e.step(np.array([2, 1]))
        _, action, after = next(x for x in feasible_actions(e, 0) if x[0] == "hold")
        horizon = math.ceil(e.action_interval_scale * e.es.model.t_wait_for_next_decrease)
        a = branch(e, action, after, np.random.get_state(), [horizon], "none")[0]
        _, _, _, _, info = e.step(np.array([1, 1]))
        self.assertEqual(a['end_gap'], max(e.best_fitness-e.f_opt, e.target_fvalue-e.f_opt))
        self.assertEqual(a['fe_used'], info['step_n_evals'])

    def test_clipped_actions_and_terminal_budget(self):
        e = self.make_env("ema")
        self.assertEqual(ranks(e), (1, 1))
        self.assertEqual([a[0] for a in feasible_actions(e, 0)], ["hold", "increase"])
        e.max_evals = e.es.neval + 5*e.es.lam
        _, action, after = next(x for x in feasible_actions(e, 0) if x[0] == "hold")
        rows = branch(e, action, after, np.random.get_state(), [2, 10], "hold")
        self.assertEqual(rows[0]["fe_used"], 2*e.es.lam)
        self.assertEqual(rows[1]["fe_used"], 5*e.es.lam)
        self.assertEqual(rows[2]["horizon"], "terminal")
        self.assertEqual(rows[2]["done"], 1)
        self.assertEqual(rows[2]["success"], 0)


if __name__ == "__main__":
    unittest.main()
