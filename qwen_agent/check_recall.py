"""Run with the desktop Python. No Qt window or model is required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import map_archive as maps
from visual_memory import memory_command


class Recall(unittest.TestCase):
    def test_search_is_separate_from_navigation(self):
        self.assertEqual(memory_command("查找绿色的球！"), ("search", "绿球"))
        self.assertEqual(
            memory_command("搜索照片 a blue chair"), ("search", "a blue chair")
        )
        self.assertEqual(memory_command("返回拍摄点"), ("view", ""))
        self.assertEqual(memory_command("重定位"), ("locate", ""))
        self.assertEqual(memory_command("继续探索"), ("resume", ""))
        for command in ("去沙发", "拿起绿球", "自主探索", "探索报告", "停止"):
            self.assertIsNone(memory_command(command))

    def test_archive_boundary(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(maps, "MAPS", Path(root)),
        ):
            folder = maps.MAPS / "1797994271406081183"
            folder.mkdir()
            for file in ("survey.npz", "cloud.ply"):
                (folder / file).touch()
            self.assertFalse(maps.available())
            with self.assertRaises(ValueError):
                maps.archive(folder.name)
            (folder / "views.ready").write_text(maps.FORMAT)
            link = maps.MAPS / "1797994271406081184"
            link.symlink_to(folder)
            self.assertEqual(maps.available(), [folder])
            self.assertEqual(maps.archive(folder.name), folder)
            for invalid in ("../" + folder.name, str(folder), link.name, 12, None):
                with self.assertRaises(ValueError):
                    maps.archive(invalid)
            (folder / "views.ready").write_text("unknown")
            self.assertFalse(maps.available())


if __name__ == "__main__":
    unittest.main()
