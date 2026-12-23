"""Smoke-test actual physics and the public walk policy without Qt/DimOS/Qwen."""

import math
import unittest

import numpy as np
from world_body import Body


class Walk(unittest.TestCase):
    def test_walk_turn_hold(self):
        body = Body(home=True)

        def run(cmd):
            for _ in range(200):
                body.step(cmd)
            self.assertEqual(body.phase, "riding")
            return body.data.qpos[:2].copy(), body.yaw

        start, _ = run((0, 0, 0))
        forward, yaw = run((0.44, 0, 0))
        turn, heading = run((0, 0, 0.5))
        end, _ = run((0, 0, 0))
        self.assertGreater(forward[0] - start[0], 1.0)
        self.assertGreater(math.remainder(heading - yaw, math.tau), 1)
        self.assertLess(np.linalg.norm(turn - end), 0.15)
        self.assertAlmostEqual(body.data.time, 16, places=5)


if __name__ == "__main__":
    unittest.main()
