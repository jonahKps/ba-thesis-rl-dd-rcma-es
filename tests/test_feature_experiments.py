"""Mixed V8–V10 and combinations, including legacy snapshots."""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from ba_thesis_rl_dd_rcma_es.config import load_yaml_mapping
from ba_thesis_rl_dd_rcma_es.features import FEATURE_PROVIDERS, select_feature_names
from ba_thesis_rl_dd_rcma_es.features.context import ObservationContext
from ba_thesis_rl_dd_rcma_es.features.observation_getter import ObservationGetter
from ba_thesis_rl_dd_rcma_es.features.spectral import bounded


def context(t=0):
    return ObservationContext(
        es=SimpleNamespace(model=SimpleNamespace(kmax=7, t_wait_for_next_decrease=100.0)),
        iteration=t, n=8, k_plus=2, k_minus=2,
        s_plus=np.array([2., 6.]), s_minus=np.array([.1, .5]),
        q_plus=1, q_minus=1, gamma_star=1.,
        eigenvalues_pre_projection=np.array([6., 2., 1.5, 1., 1., .8, .5, .1]),
        f_values=np.array([1., 2.]), previous_f_values=np.array([3., 4.]))


class ExperimentTests(unittest.TestCase):
    def test_presets(self):
        root = Path(__file__).resolve().parents[1] / 'configs/training'
        legacy = select_feature_names()
        self.assertEqual(len(legacy), 16)
        base = load_yaml_mapping(root / 'mixed_v4.yaml')
        for tag, size in zip(('v4','v8','v9','v10','ab','ac','bc','abc'), (16,20,18,17,22,21,19,23)):
            cfg = load_yaml_mapping(root / f'mixed_{tag}.yaml')
            flags = cfg['features']
            names = select_feature_names([k for k,v in flags.items() if not v],
                                         enabled_groups=[k for k,v in flags.items() if v])
            self.assertEqual(len(names), size)
            self.assertEqual(select_feature_names(saved_features=names), names)
            self.assertEqual(cfg['run_name'], base['run_name'].replace('mixed_v4', 'mixed_' + tag))
            self.assertEqual(dict(cfg, features=base['features'], run_name=base['run_name']), base)

    def setUp(self):
        self.names = select_feature_names(enabled_groups=['eigen_growth','internal_gap',
                                                         'boundary_gap','adaptive_progress'])
        self.obs = ObservationGetter(self.names, list(FEATURE_PROVIDERS))
        self.c = context()
        self.c.es.flg_c_update = False
        self.obs.reset(self.c)

    def step(self):
        self.c.iteration += 1
        self.obs.update_after_tell(self.c)
        return dict(zip(self.names, self.obs.get()))

    def test_gaps_and_order(self):
        v = self.step()
        for name, ratio in [('internal_gap_plus', 3), ('internal_gap_minus', 5),
                            ('boundary_gap_plus', 2/1.5), ('boundary_gap_minus', .8/.5)]:
            self.assertAlmostEqual(v['eigen_' + name], bounded(math.log(ratio)))
        self.c.q_minus = 0
        self.c.projection_available = False
        self.assertEqual(self.step()['eigen_boundary_gap_plus'], 0)
        self.c.projection_available = True
        self.assertEqual(self.step()['eigen_boundary_gap_minus'], 0)

    def test_growth(self):
        self.assertEqual(self.step()['eigen_growth_plus_min'], 0)
        self.c.s_plus *= 2
        self.c.s_minus /= 2
        v = self.step()
        for side in ('plus','minus'):
            for suffix in ('min','second_min'):
                self.assertAlmostEqual(v[f'eigen_growth_{side}_{suffix}'],
                                       bounded(-math.expm1(-.1)*20*math.log(2)))
        self.c.k_plus = 1
        self.c.s_plus = np.array([8.])
        v = self.step()
        self.assertEqual(v['eigen_growth_plus_min'], 0.)
        self.assertEqual(v['eigen_growth_plus_second_min'], 0.)
        self.assertEqual(v['eigen_internal_gap_plus'], 0.)
        self.assertGreater(v['eigen_growth_minus_min'], 0.)
        self.c.s_plus /= 2
        self.assertLess(self.step()['eigen_growth_plus_min'], 0.)

    def test_progress_memory(self):
        self.step()
        self.c.es.model.t_wait_for_next_decrease = 200
        self.c.k_plus = 1
        self.c.s_plus = np.array([2.])
        self.c.f_values = self.c.previous_f_values
        v = self.step()
        self.assertAlmostEqual(v['pop_rank_ema_fast'], math.exp(-4/40))
        self.assertAlmostEqual(v['pop_rank_ema_slow'], math.exp(-.5/40))
        self.obs.reset(self.c)
        self.assertEqual(self.step()['pop_rank_ema_slow'], 0.)
