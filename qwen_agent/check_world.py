"""Fast, deterministic world tests. No model, PyQt, MuJoCo or GPU required."""

import json
import unittest

import numpy as np
from world_agent import check_intent, describe, shortcut
from world_plan import ZERO, Mission, parse, segment_clear, waypoint


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.m = Mission()

    def test_input(self):
        self.assertEqual(
            shortcut("先去红箱，再左转，最后回到起点"), ["红箱", "左转", "起点"]
        )
        self.assertEqual(shortcut("一直跟着蓝色箱子"), ["跟随蓝箱"])
        self.assertEqual(shortcut("停下"), ["停止"])
        for x in [
            "跟随蓝箱，绿点",
            "左转，" * 10 + "转身",
            "跳高",
            "去红箱，搬箱子",
            None,
        ]:
            self.assertEqual(parse(x), [])
        self.assertTrue(self.m.submit(["左转"]))
        for plan in [None, ["重置"], ["跟随红箱", "等待"], ["左转"] * 11]:
            self.assertFalse(self.m.submit(plan))
        self.assertEqual(self.m.queue, ["左转"])

    def test_search_and_reacquire(self):
        m = self.m
        m.first_person = True
        m.submit(["蓝箱"])
        for k in range(21):
            v = m.update(k * 0.02, [0, 0], 0, 0, 0, "riding")
            self.assertGreater(abs(v[2]), 0.1)
            self.assertEqual(tuple(v[:2]), (0.0, 0.0))
        self.assertFalse(m.done)
        self.assertIsNone(m.target)
        m.observe({"蓝箱": [2.05, 0.0]}, 0.5)
        m.update(0.5, [0, 0], 0, 0, 0, "riding")
        self.assertAlmostEqual(m.target[0], 1.12)
        self.assertNotIn("寻找", m.status)

    def test_order(self):
        q = "去看看两个箱子，按蓝色在前红色在后的顺序，左转，然后回出发地。"
        self.assertFalse(check_intent(q, ["蓝箱", "红箱", "左转", "起点"]))
        for plan in [
            ["蓝箱", "红箱", "左转"],
            ["蓝箱", "红箱", "起点"],
            ["红箱", "蓝箱", "左转", "起点"],
        ]:
            self.assertTrue(check_intent(q, plan))
        self.assertEqual(
            json.loads(describe({"events": list(range(32))}))["events"],
            list(range(24, 32)),
        )

    def test_goal_requires_stillness(self):
        m = self.m
        m.submit(["起点", "蓝箱"])
        for k in range(50):
            m.update(k * 0.02, [0, 0], 0, 0.3, 0, "riding")
        self.assertFalse(m.done)
        for k in range(21):
            m.update(1 + k * 0.02, [0, 0], 0, 0, 0, "riding")
        self.assertEqual(m.done, ["起点"])
        self.assertEqual(m.status, "等待重新观测")
        m.stop()
        self.assertFalse(m.queue)
        self.assertEqual(m.update(2, [0, 0], 0, 0, 0, "riding"), ZERO)

    def test_follow_and_occlusion(self):
        m = self.m
        m.submit(["跟随红箱"])
        for k in range(26):
            m.observe({"红箱": [1, 0]}, k * 0.02)
            m.update(k * 0.02, [0, 0], 0, 0, 0, "riding")
        self.assertIn("已停稳", m.status)
        self.assertFalse(m.done)
        m.observe({"红箱": [1.14, 0]}, 1.0)
        m.update(1.0, [0, 0], 0, 0, 0, "riding")
        self.assertAlmostEqual(m.target[0], 0.14)  # observation is half-smoothed
        self.assertEqual(m.update(1.6, [0, 0], 0, 0, 0, "riding"), ZERO)
        self.assertEqual(m.status, "等待重新观测")
        m.observe({"红箱": [3, 0]}, 70.0)
        self.assertGreater(m.update(70.0, [0, 0], 0, 0, 0, "riding")[0], 0)
        self.assertTrue(m.queue)

    def test_interrupted_by_fall(self):
        m = self.m
        m.submit(["起点"])
        self.assertEqual(m.update(1, [0, 0], 0, 0, 0, "settling"), ZERO)
        self.assertEqual(m.update(2, [0, 0], 0, 0, 0, "getup"), ZERO)
        self.assertFalse(m.done)
        self.assertGreater(m.update(3, [-1, 0], 0, 0, 0, "riding")[0], 0)
        self.assertEqual(m.update(4, [0, 0], 0, 0, 0, "locked"), ZERO)
        self.assertFalse(m.queue)
        self.assertFalse(m.done)

    def test_detour(self):
        a, b, c = np.array([0.0, 0.0]), np.array([3.0, 0.0]), np.array([1.5, 0.0])
        self.assertFalse(segment_clear(a, b, [c]))
        turn = waypoint(a, b, [c])
        self.assertTrue(segment_clear(a, turn, [c]))
        self.assertGreater(abs(turn[1]), 0.6)
        self.assertIsNone(waypoint(a, b, [b]))


if __name__ == "__main__":
    unittest.main()
