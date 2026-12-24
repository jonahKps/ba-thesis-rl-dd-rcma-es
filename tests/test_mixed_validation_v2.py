import math
import runpy
import unittest
from pathlib import Path

from ba_thesis_rl_dd_rcma_es.config import load_yaml_mapping
from ba_thesis_rl_dd_rcma_es.problem_sets import resolve_validation_set

ROOT = Path(__file__).resolve().parents[1]
ratios = runpy.run_path(str(ROOT / "scripts/temp_inspect_training.py"))["validation_ratios"]


class MixedValidationTests(unittest.TestCase):
    def setUp(self):
        cfg = load_yaml_mapping(ROOT / "configs/problem_sets/validation_mixed_v2.yaml")
        cases = resolve_validation_set(cfg, 80)["problems"]
        self.assertEqual(len(cases), 10)
        self.base = [dict(case, dimension=80, seed=10000, n_evals=100, success=1)
                     for case in cases]

    def test_presets(self):
        a, b = [load_yaml_mapping(ROOT / f"configs/training/mixed_v{i}.yaml") for i in (4, 5)]
        self.assertNotEqual(a.pop("run_name"), b.pop("run_name"))
        self.assertEqual(a["ppo"].pop("net_arch"), [64, 64])
        self.assertEqual(b["ppo"].pop("net_arch"), [128, 128])
        self.assertEqual(a, b)

    def test_family_weights_and_legacy(self):
        data = [dict(r, n_evals=50 if r["function"] == "rotated_cigar_discus" else 100)
                for r in self.base]
        overall, old, balanced = ratios(self.base, data[::-1])
        self.assertAlmostEqual(overall, .5**.4)
        self.assertAlmostEqual(old, .5**(4/6))
        self.assertAlmostEqual(balanced, .5**.25)
        data[0]["success"] = 0
        overall, legacy, balanced = ratios(self.base, data)
        self.assertTrue(math.isinf(overall) and math.isinf(balanced))
        self.assertAlmostEqual(legacy, old)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            ratios(self.base, self.base[:-1])
        with self.assertRaises(ValueError):
            ratios(self.base, self.base + self.base[:1])
