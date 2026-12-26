import importlib.util
import sys
import types
import unittest
from pathlib import Path

mlx_module = types.ModuleType("mlx")
core_module = types.ModuleType("mlx.core")
mlx_module.core = core_module
sys.modules.setdefault("mlx", mlx_module)
sys.modules.setdefault("mlx.core", core_module)
PROBE = Path(__file__).resolve().parents[1] / "scripts/r454_g11_probe.py"
SPEC = importlib.util.spec_from_file_location("r454_g11_probe", PROBE)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def make_record(g_margin, f_margin, repeat=0, g_pair=(1, 2), f_pair=(1, 2)):
    return {
        "repeat": repeat,
        "graded": {
            "top2": {"margin": g_margin, "token_ids": list(g_pair)},
            "chosen_token": g_pair[0],
        },
        "fast": {
            "top2": {"margin": f_margin, "token_ids": list(f_pair)},
            "chosen_token": f_pair[1],
        },
    }


class VerdictTests(unittest.TestCase):
    def test_near_tie_confirmed(self):
        records = [make_record(0.01, 0.01, 0), make_record(0.04, 0.05, 1)]
        result = probe.evaluate(records)
        self.assertEqual(result["verdict"], "NEAR_TIE_CONFIRMED")
        self.assertTrue(result["margin_below_own_spread"])

    def test_clear_separation_refuted(self):
        records = [make_record(1.0, 1.0, 0), make_record(1.1, 1.1, 1)]
        result = probe.evaluate(records)
        self.assertEqual(result["verdict"], "NEAR_TIE_REFUTED")
        self.assertEqual(result["reason"], "margin_not_below_own_spread")

    def test_exact_tie_uses_zero_guard(self):
        records = [make_record(0.0, 0.0, 0), make_record(0.0, 0.0, 1)]
        result = probe.evaluate(records)
        self.assertEqual(result["verdict"], "NEAR_TIE_CONFIRMED")

    def test_pair_mismatch_refuted(self):
        records = [
            make_record(0.01, 0.01, 0, f_pair=(2, 3)),
            make_record(0.04, 0.05, 1, f_pair=(2, 3)),
        ]
        result = probe.evaluate(records)
        self.assertEqual(result["verdict"], "NEAR_TIE_REFUTED")
        self.assertIn("top2_pair_mismatch", result["reason"])

    def test_no_logits_access(self):
        result = probe.evaluate([{"status": "NO_LOGITS_ACCESS"}])
        self.assertEqual(result["verdict"], "NO_LOGITS_ACCESS")


if __name__ == "__main__":
    unittest.main()
