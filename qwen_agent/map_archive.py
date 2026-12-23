"""A saved view is addressed by map id and scan number, never by supplied coordinates."""

import re
from pathlib import Path

MAPS = Path(__file__).resolve().parents[1] / ".runtime/qwen_agent/maps"
FORMAT = "indoor-scan-1"


def archive(name):
    if not isinstance(name, str) or not re.fullmatch(r"[0-9]{15,21}", name):
        raise ValueError("无效地图编号")
    path = MAPS / name
    if not ready(path):
        raise ValueError("此地图没有配套关键帧，请重新探索一次")
    return path


def ready(path):
    try:
        return (
            not path.is_symlink()
            and (path / "views.ready").read_text() == FORMAT
            and (path / "survey.npz").is_file()
            and (path / "cloud.ply").is_file()
        )
    except (OSError, UnicodeError):
        return False


def available():
    return sorted(
        (
            p.parent
            for p in MAPS.glob("*/views.ready")
            if re.fullmatch(r"[0-9]{15,21}", p.parent.name) and ready(p.parent)
        ),
        reverse=True,
    )


def photo(path, index):
    return path / f"eye-{index:04d}.jpg"


MAP_JOBS = {"locate": "历史地图重定位", "resume": "继续探索", "view": "返回拍摄点"}
