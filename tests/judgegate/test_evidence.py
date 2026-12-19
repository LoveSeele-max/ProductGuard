"""Run with JudgeGate's environment, no models required."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from judge_targets import EvidenceError, measure


class EvidenceTests(unittest.TestCase):
    def test_offset_and_excluded_prop(self):
        p = np.zeros((80, 60), bool)
        p[12:32, 8:28] = True
        q = np.roll(p, 5, axis=1)
        q[68:71, 3:9] = True
        mask, row = measure(p, q)
        self.assertEqual(int(mask.sum()), 400)
        self.assertEqual(row, dict(iou=0.6, dx_px=5.0, dy_px=0.0, drift_pct=5.0,
                                   area_delta_pct=0.0, excluded_px=18))

    def test_no_overlap(self):
        p = np.eye(8, dtype=bool)
        with self.assertRaises(EvidenceError):
            measure(p, ~p)
        with self.assertRaises(EvidenceError):
            measure(p, np.zeros_like(p))

    def test_touching_prop_is_not_separable(self):
        p = np.zeros((32, 32), bool)
        p[6:16, 6:16] = True
        q = p.copy()
        q[6:16, 16:26] = True
        _, row = measure(p, q)
        self.assertEqual(row["area_delta_pct"], 100)
        self.assertEqual(row["excluded_px"], 0)
