"""Regression tests for session boundaries, plate movement and speech."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from home_language import recall
from home_memory import SpatialMemory
from home_plan import HomeMission


class SpatialTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "memory.json"
        self.m = SpatialMemory(self.path)

    def test_frames_and_provenance(self):
        m = self.m
        m.record("红箱", [5.6, -2, 0.44], "RGB-D")
        m.start_scan([1, 1], math.pi / 2)
        m.record("蓝箱", [5.9, 0.8, 0.45], "RGB-D")
        self.assertNotIn("红箱", m.labels())
        np.testing.assert_allclose(m.labels()["蓝箱"]["xyz"], [-0.2, -4.9, 0.45])
        m.finish(self.path.parent)
        self.assertTrue((self.path.parent / "semantics.json").is_file())
        m2 = SpatialMemory(self.path)
        p = HomeMission()
        m2.begin(p)
        self.assertFalse(p.memory)
        self.assertFalse(m2.current)
        p.submit(["蓝箱"])
        p.update(0.0, [0.0, 0.0], 0.0, 0.0, 0.0, "riding")
        self.assertEqual(p.search[0], "书房")
        self.assertFalse(p.done)
        self.assertIn(
            "待确认", recall("蓝箱在哪", {"prior": m2.prior, "places": {}, "lost": {}})
        )

    def test_restored_labels_are_not_fresh_observations(self):
        m = self.m
        m.start_scan([1, 1], 0)
        m.record("绿球", [1, 0, 0.2], "RGB-D")
        m.finish(self.path.parent)
        other = SpatialMemory()
        other.start_scan([-2, 0], math.pi)
        other.restore_labels(self.path.parent)
        self.assertFalse(other.current or other.prior)
        self.assertTrue(other.labels()["绿球"]["historical"])
        self.assertEqual(other.labels()["绿球"]["xyz"], [0, -1, 0.2])
        other.record("绿球", [-2, -2, 0.2], "RGB-D")
        self.assertNotIn("historical", other.labels()["绿球"])
        other.invalidate("绿球")
        self.assertNotIn("绿球", other.labels())

    def test_old_location_empty(self):
        self.m.record("红箱", [5.8, -2, 0.44], "RGB-D")
        self.m.flush()
        m = SpatialMemory(self.path)
        p = HomeMission()
        m.begin(p)
        m.last_landmark = 2.0
        eye = SimpleNamespace(visible={}, regions={}, cleared=lambda _: False)
        m.observe(p, eye, 0.0, "riding")
        m.observe(p, eye, 0.6, "riding")
        self.assertIn("红箱", p.hints)
        eye.cleared = lambda _: True
        m.observe(p, eye, 0.8, "riding")
        m.observe(p, eye, 1.3, "riding")
        self.assertEqual(p.lost, {"红箱": "储物间"})
        m.flush()
        m = SpatialMemory(self.path)
        m.begin(p)
        self.assertFalse(p.hints)
        m.record("红箱", [-0.4, -1.2, 0.4], "RGB-D")
        m.flush()
        SpatialMemory(self.path).begin(p)
        self.assertEqual(p.hints, {"红箱": "客厅"})


if __name__ == "__main__":
    unittest.main()
