"""Indoor planning, sensor and language tests without the simulator or model."""

import itertools
import json
import unittest
from types import SimpleNamespace

import numpy as np
from home_language import recall, refer
from home_layout import DEST, ROOMS, TOUR, free, room, route
from home_plan import HomeMission
from world_agent import describe, shortcut
from world_plan import Mission


class Indoor(unittest.TestCase):
    def setUp(self):
        self.p = HomeMission()

    def test_commands(self):
        self.assertEqual(
            shortcut("去书房找蓝箱，再左转，最后回到起点", True),
            ["书房", "蓝箱", "左转", "起点"],
        )
        self.assertEqual(shortcut("小千，预设巡检", True), TOUR)
        self.assertEqual(shortcut("小千，探索全屋", True), ["自主探索"])
        self.assertEqual(shortcut("开始建图", True), ["自主探索"])
        self.assertFalse(shortcut("自主探索"))
        self.assertEqual(shortcut("请去客厅的沙发旁边", True), ["客厅", "沙发"])
        self.assertEqual(shortcut("一直跟着绿色小球", True), ["跟随绿球"])
        self.assertFalse(shortcut("书房"))
        self.assertFalse(Mission().submit(["绿球"]))
        self.assertFalse(self.p.submit(["跟随绿球", "客厅"]))
        self.assertFalse(self.p.submit(["卧室"]))
        self.assertFalse(self.p.submit([], [2.65, 0]))

    def test_walk_only(self):
        for task in ("挥手", "粉箱放绿垫", "拿起红箱", "叠方巾", "起身"):
            self.assertFalse(self.p.submit([task]))
            self.assertFalse(shortcut(task, True))
        self.assertTrue(self.p.submit(["书房", "起点"], supervised=True))
        self.p.advance("已到达")
        self.assertEqual(self.p.pending["options"], ["继续", "停止"])
        self.assertFalse(self.p.resolve(self.p.serial, "拿起绿球"))
        self.assertTrue(self.p.resolve(self.p.serial, "继续"))
        self.assertEqual(self.p.queue, ["起点"])

    def test_refer(self):
        _, subject = refer("蓝色箱子在哪")
        self.assertEqual(shortcut(refer("那就去找它", subject)[0], True), ["蓝箱"])
        self.assertIsNone(refer("红箱和蓝箱呢", subject)[1])
        self.assertNotIn("绿球", refer("它们在哪", "绿球")[0])

    def test_doors(self):
        a, b = ROOMS["书房"], ROOMS["储物间"]
        path = [a, *route(a, b, [])]
        self.assertIn("客厅", [room(p) for p in path])
        for start, end in itertools.pairwise(path):
            for point in np.linspace(start, end, 120):
                self.assertTrue(free(point, 0.30))
        for xy in DEST.values():
            self.assertTrue(route((0, 0), xy, []))
        self.assertFalse(route(a, b, [(2.65, -1.55)]))

    def test_commands_interrupt(self):
        self.p.submit(TOUR)
        self.p.update(1.0, (0.0, 0.0), 0, 0, 0, "riding")
        self.assertTrue(self.p.path)
        self.p.submit(["左转"])
        self.assertFalse(self.p.path)
        self.assertEqual(self.p.queue, ["左转"])
        self.p.stop()
        self.assertFalse(self.p.queue)

    def test_view_and_memory(self):
        p = self.p
        eye = SimpleNamespace(
            visible={"红箱": np.array([5.9, -2.3, 0.44])},
            regions={"红箱": 1},
            cleared=lambda _: False,
        )
        p.observe_eye(eye, 0.0, "riding")
        self.assertEqual(room(p.memory["红箱"]), "储物间")
        eye.visible["红箱"] = np.array([1.2, -1.3, 0.44])
        p.observe_eye(eye, 0.1, "riding")
        self.assertEqual(room(p.memory["红箱"]), "储物间")
        eye.visible.clear()
        eye.regions.clear()
        p.observe_eye(eye, 10.0, "riding")
        p.observe_eye(eye, 15.0, "riding")
        self.assertIn("红箱", p.memory)
        eye.cleared = lambda _: True
        p.observe_eye(eye, 16.0, "riding")
        p.observe_eye(eye, 16.2, "riding")
        self.assertIn("红箱", p.memory)
        p.observe_eye(eye, 16.5, "riding")
        self.assertNotIn("红箱", p.memory)
        self.assertNotIn("红箱", p.stamp)
        self.assertEqual(p.lost, {"红箱": "储物间"})
        eye.visible["红箱"] = np.array([1.2, -1.3, 0.44])
        p.observe_eye(eye, 17.0, "riding")
        self.assertFalse(p.lost)
        self.assertEqual(room(p.memory["红箱"]), "客厅")

    def test_no_blind_arrival(self):
        self.p.observe({"红箱": [1.0, 0]}, 0.0)
        self.p.submit(["红箱", "左转"])
        for t in np.arange(12.0, 17.0, 0.02):
            self.p.update(t, [0.06, 0], 0, 0, 0, "riding")
        self.assertFalse(self.p.done)
        self.assertIn("未能确认", self.p.status)

    def test_report(self):
        state = {"radar": {}}
        self.assertIn("没有雷达地图", recall("探索报告", state))
        state.update(steps=["自主探索"], radar={"points": 100, "area": 14.9})
        self.assertIn("正在探索", recall("探索进度", state))
        state["steps"] = []
        self.assertIn("已中止", recall("探索报告", state))
        state["radar"]["saved"] = "sample"
        self.assertIn("已返航", recall("探索报告", state))

    def test_memory_answer(self):
        s = {
            "room": "客厅",
            "visible": {},
            "places": {"蓝箱": "书房"},
            "seen": {"蓝箱": [5, 1, 12.0]},
            "lost": {"红箱": "客厅"},
            "boxes": {"绿球": [0.5, 0.2]},
        }
        self.assertIn("12 秒前", recall("蓝箱在哪里？", s))
        self.assertIn("已经不在", recall("红箱在哪", s))
        self.assertIn("还没见过", recall("绿球在哪", s))
        self.assertNotIn("boxes", json.loads(describe(s)))
        s["visible"]["蓝箱"] = [5, 1, 0.44]
        self.assertIn("现在能看到", recall("蓝箱在哪", s))


if __name__ == "__main__":
    unittest.main()
