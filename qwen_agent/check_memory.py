"""Offline checks for the actual DimOS map snapshot and CLIP/Chroma interfaces."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import radar_nav
from check_radar import fixture
from map_archive import photo
from radar_restore import Relocalizer
from radar_scan import measure
from radar_slam import ScanMap
from vision_index import Index


class Memory(unittest.TestCase):
    def test_map_round_trip(self):
        model, data = fixture(1.28)
        m = ScanMap()
        for x in np.linspace(0, 1.0, 21):
            scan = measure(model, data, [x, 0], 0, None)
            self.assertTrue(m.integrate(scan))
            m.poses.append(m.pose.copy())
            m.ranges.append(scan.copy())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(radar_nav, "MAPS", Path(tmp)),
        ):
            path = Path(radar_nav.save(m))
            loaded = ScanMap()
            matcher = Relocalizer(loaded, path)
            test = measure(model, data, [0.3, 0], 0.15, None)
            for expected in (False, False, True):
                self.assertEqual(matcher.verify(loaded, test), expected)
            self.assertLess(math.dist(loaded.pose, [0.3, 0, 0.15]), 0.08)

    def test_local_clip_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path / "survey.npz", poses=[[1.0, 2.0, 0.5], [3.0, 4.0, 0.0]])
            for i, color in enumerate(((0, 0, 245), (0, 200, 0))):
                frame = np.full((224, 224, 3), color, np.uint8)
                self.assertTrue(cv2.imwrite(str(photo(path, i)), frame))
            index = Index(path)
            index.build()
            index.build()
            self.assertEqual(index.count, 2)
            self.assertEqual(index.search("solid red background")[0]["index"], 0)
            self.assertEqual(index.search("solid green background")[0]["index"], 1)
            self.assertTrue(math.isfinite(index.search("沙发")[0]["score"]))


if __name__ == "__main__":
    unittest.main()
