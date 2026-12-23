"""Range-only DimOS integration in two unseen MuJoCo rooms. No actor or GPU needed."""

import math
import unittest

import mujoco as mj
import numpy as np
from radar_nav import Survey
from radar_restore import seed_pose
from radar_scan import UNITS, measure
from radar_slam import ScanMap, cell, rotation


def fixture(door):
    spec = mj.MjSpec()

    def wall(x, y, w, h):
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX, pos=[x, y, 1.1], size=[w, h, 1.1]
        )

    for y in [-3, 3]:
        wall(1.8, y, 4.3, 0.07)
    for x in [-2.5, 6.1]:
        wall(x, 0, 0.07, 3)
    edge = door - 0.95
    wall(1.9, (-3 + edge) / 2, 0.06, (3 + edge) / 2)
    edge = door + 0.95
    wall(1.9, (3 + edge) / 2, 0.06, (3 - edge) / 2)
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


class Blind(unittest.TestCase):
    def test_relocalization_rejects_missing_ranges(self):
        s = Survey()
        with self.assertRaisesRegex(ValueError, "有效回波不足"):
            seed_pose(s.map, np.full(len(UNITS), np.inf))
        self.assertFalse(s.path)

    def test_lost(self):
        s = Survey()
        for _ in range(5):
            s.step(np.full(len(UNITS), np.inf))
        self.assertTrue(s.failure)
        self.assertFalse(s.path)
        self.assertTrue((s.map.grid == -1).all())

    def test_dynamic_obstacle(self):
        model, data = fixture(1.28)
        scan = measure(model, data, [0, 0], 0, None)
        m = ScanMap()
        self.assertTrue(m.integrate(scan))
        x, y = cell([1.0, 0.0])
        self.assertEqual(m.grid[y, x], 0)
        obstacle = scan.copy()
        obstacle[:5] = 1.0
        self.assertTrue(m.integrate(obstacle))
        self.assertEqual(m.grid[y, x], 100)
        self.assertTrue(m.integrate(scan))
        self.assertEqual(m.grid[y, x], 100)
        for _ in range(4):
            self.assertTrue(m.integrate(scan))
        self.assertEqual(m.grid[y, x], 0)

    def test_scan_noise(self):
        model, data = fixture(-1.28)
        m = ScanMap()
        rng = np.random.default_rng(18)
        for t in np.linspace(0.0, 1.0, 45):
            x, y, yaw = 0.81 * t, 0.31 * math.sin(4 * t), 1.6 * t
            scan = measure(model, data, [x, y], yaw, None)
            self.assertTrue(m.integrate(scan + rng.normal(0, 0.003, len(scan))))
            self.assertLess(math.dist(m.pose[:2], [x, y]), 0.06)
            self.assertLess(abs(m.pose[2] - yaw), 0.04)

    def test_changed_doors(self):
        for door in [1.28, -1.28]:
            with self.subTest(door=door):
                model, data = fixture(door)
                nav = Survey()
                origin = np.array([-0.23, 0.11])
                angle = 0.46
                pose = np.array([*origin, angle])
                errors = []
                far = False
                for _ in range(800):
                    scan = measure(model, data, pose[:2], pose[2], None)
                    nav.step(scan)
                    self.assertFalse(nav.failure)
                    est = nav.map.pose
                    errors.append(
                        np.linalg.norm(est[:2] - (pose[:2] - origin) @ rotation(-angle))
                    )
                    if abs(pose[0] - 1.9) < 0.17:
                        self.assertLess(abs(pose[1] - door), 0.67)
                    if pose[0] > 3:
                        far = True
                    if nav.returning and np.linalg.norm(est[:2]) < 0.15:
                        break
                    if not nav.path:
                        continue
                    delta = nav.path[0] - est[:2]
                    err = math.atan2(delta[1], delta[0]) - est[2]
                    err = math.atan2(math.sin(err), math.cos(err))
                    heading = pose[2] - est[2]
                    pose[2] += np.clip(err, -0.07, 0.07)
                    if abs(err) < 0.72:
                        pose[:2] += (
                            delta
                            @ rotation(heading)
                            / max(1, np.linalg.norm(delta) / 0.08)
                        )
                print(
                    "Door",
                    door,
                    "furthest error",
                    round(max(errors), 4),
                    "scans",
                    nav.map.count,
                    "returned",
                    nav.returning,
                    "entered",
                    far,
                )
                self.assertTrue(far)
                self.assertTrue(nav.returning)
                self.assertLess(max(errors), 0.06)
                self.assertLess(math.dist(pose[:2], origin), 0.22)


if __name__ == "__main__":
    unittest.main()
