"""Camera observations in a versioned apartment frame. No historical value is live evidence."""

import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from home_layout import FURNITURE, ITEMS, ROOMS, room
from world_station import X

STATIONS = {**FURNITURE, "工作台": (X, 0, 0.15, 0.41)}
MOVABLE = (*ITEMS, "粉箱")
FRAME = "g1-home-bench-v2"
STORE = Path(__file__).resolve().parents[1] / ".runtime/qwen_agent/indoor-memory.json"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def landmarks(optics):
    """Associate actual RGB-D surface returns with the fixed furniture footprints."""
    eye, f, right, up, scale, depth = optics
    h, w = depth.shape
    y, x = np.mgrid[2:h:5, 2:w:5]
    z = depth[y, x]
    take = (z > 0.35) & (z < 4.1)
    ray = f + scale * (
        (x[take] + 0.5 - w / 2)[:, None] * right + (h / 2 - 0.5 - y[take])[:, None] * up
    )
    pts = eye + ray * z[take, None]
    pts = pts[(pts[:, 2] > 0.08) & (pts[:, 2] < 1.95)]
    for name, (cx, cy, rx, ry) in STATIONS.items():
        sel = pts[
            (abs(pts[:, 0] - cx) < rx + 0.014) & (abs(pts[:, 1] - cy) < ry + 0.014)
        ]
        if len(sel) >= 12:
            yield name, np.median(sel, axis=0), len(sel)


class SpatialMemory:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.current = {}
        self.archive = {}
        self.warning = ""
        self.empty_since = {}
        self.last_write = -10
        self.last_landmark = -10
        self.dirty = False
        self.survey = {}
        self.map_history = {}
        self.anchor = None
        self.recording = False
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                if data["frame"] == FRAME:
                    for n, v in data["records"].items():
                        if (
                            (n in MOVABLE or n in STATIONS)
                            and v["room"] in ROOMS
                            and len(v["xyz"]) == 3
                            and all(math.isfinite(x) for x in v["xyz"])
                            and 0 <= v["time"] <= time.time() + 86400
                        ):
                            self.archive[n] = v
            except (OSError, KeyError, TypeError, AttributeError, ValueError):
                self.warning = "历史记忆无法读取，使用本次观测。"
                self.path = None
        self.prior = dict(self.archive)

    def begin(self, plan):
        # Only a room hint is passed, never a previous object's exact target.
        plan.hints = {
            n: v["room"]
            for n, v in self.prior.items()
            if n in ITEMS and not v.get("missing")
        }
        if self.warning:
            plan.note(self.warning)
        if plan.hints:
            plan.note(f"载入 {len(plan.hints)} 条历史寻物线索，需重新确认")

    def start_scan(self, xy, yaw):
        self.survey = {}
        self.map_history = {}
        self.recording = True
        self.anchor = (np.array(xy), float(yaw))

    def restore_labels(self, folder):
        """These observations already use the old scan frame. Keep them display-only."""
        source = Path(folder) / "semantics.json"
        if not source.is_file():
            return
        try:
            data = json.loads(source.read_text())
            if data["frame"] != "scan-origin":
                return
            self.map_history = {
                name: {**rec, "historical": True}
                for name, rec in data["labels"].items()
                if (name in MOVABLE or name in STATIONS)
                and not rec.get("missing")
                and len(rec["xyz"]) == 3
                and all(math.isfinite(x) for x in rec["xyz"])
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.warning = "历史标签无法读取，仅显示本次观测。"

    def record(self, n, pt, evidence, count=0):
        def mark(records):
            old = records.get(n)
            if count and old and old.get("pixels", 0) > count:
                return
            records[n] = {
                "room": room(pt),
                "xyz": np.round(pt, 3).tolist(),
                "source": evidence,
                "time": stamp,
                "pixels": count,
            }

        stamp = time.time()
        mark(self.current)
        if self.recording:
            mark(self.survey)
        self.dirty = True

    def observe(self, p, eye, t, phase):
        if phase != "riding":
            return
        for n, v in eye.visible.items():
            if n == "粉箱" and 0.79 < v[2] < 1.25:
                self.record(n, v, "RGB-D")
            elif n in ITEMS and p.stamp.get(n) == t:
                self.record(n, np.r_[p.memory[n], v[2]], "RGB-D")
        # A hint expires only after an uninterrupted view of the empty old spot.
        for n in list(p.hints):
            if n in p.memory or n in p.lost:
                p.hints.pop(n)
                continue
            if n in eye.regions or not eye.cleared(self.prior[n]["xyz"][:2]):
                self.empty_since.pop(n, None)
                continue
            if t - self.empty_since.setdefault(n, t) >= 0.4:
                p.lost[n] = p.hints.pop(n)
                p.note(f"{n}历史位置已空，撤销旧线索")
        for n in p.lost:
            self.invalidate(n)
        if t - self.last_landmark > 0.35:
            self.last_landmark = t
            for n, point, count in landmarks(eye.optics):
                self.record(n, point, "RGB-D + 家具区域", count)
        if t - self.last_write >= 3:
            self.last_write = t
            self.flush()

    def invalidate(self, n):
        self.map_history.pop(n, None)
        for records in [self.current, self.archive] + (
            [self.survey] if self.recording else []
        ):
            if n in records and not records[n].get("missing"):
                records[n] = {**records[n], "missing": True}
                self.dirty = True

    def flush(self):
        if not self.path or not self.dirty:
            return
        self.archive.update(self.current)
        try:
            write_json(self.path, {"frame": FRAME, "records": self.archive})
            self.dirty = False
        except OSError:
            self.warning = "本地记忆写入失败，本轮继续使用内存。"

    def labels(self):
        if self.anchor is None:
            return {}
        xy, yaw = self.anchor
        c, s = math.cos(yaw), math.sin(yaw)
        labels = dict(self.map_history)
        for name, rec in self.survey.items():
            if rec.get("missing"):
                labels.pop(name, None)
                continue
            pt = np.array(rec["xyz"])
            pt[:2] = (pt[:2] - xy) @ np.array([[c, -s], [s, c]])
            labels[name] = {**rec, "xyz": pt.round(3).tolist()}
        return labels

    def finish(self, folder):
        try:
            write_json(
                Path(folder) / "semantics.json",
                {"frame": "scan-origin", "labels": self.labels()},
            )
        except OSError:
            self.warning = "点云已保存，语义标签写入失败。"
        self.flush()
