"""Closed-loop tasks for the continuous desktop world, independent of Qt and CUDA."""

import math
import re
from collections import deque

import numpy as np
from world_station import X, park

BOX_NAMES = ("红箱", "蓝箱")
MARKS = {"起点": (0.0, 0.0), "绿点": (3.4, 0.0), "黄点": (0.0, 2.3)}
FOLLOW = ("跟随红箱", "跟随蓝箱")
ACTIONS = (
    *BOX_NAMES,
    "工作台",
    *MARKS,
    "左转",
    "右转",
    "转身",
    "前进",
    "后退",
    "等待",
    "看红箱",
    "看蓝箱",
    *FOLLOW,
)
ZERO = (0.0, 0.0, 0.0)


def parse(text, actions=ACTIONS):
    if not isinstance(text, str) or len(text) > 100:
        return []
    parts = [s.strip() for s in re.split(r"[,，、>→]", text)]
    return (
        parts
        if 1 <= len(parts) <= 10
        and all(s in actions for s in parts)
        and not any(s.startswith("跟随") for s in parts[:-1])
        else []
    )


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading(v):
    return math.atan2(v[1], v[0])


def segment_clear(a, b, boxes):
    delta = b - a
    for center in boxes:
        t = max(0, min(1, (center - a) @ delta / max(1e-9, delta @ delta)))
        if np.linalg.norm(center - (a + t * delta)) < 0.63 and (
            t > 0 or (center - a) @ delta > 0
        ):
            return False
    return True


def waypoint(start, end, boxes):
    """Visibility graph around the observed movable boxes. Recompute on changes."""
    if segment_clear(start, end, boxes):
        return end
    points = [start, end]
    for box in boxes:
        for angle in np.arange(8) * math.pi / 4:
            point = box + 0.87 * np.array([math.cos(angle), math.sin(angle)])
            if all(np.linalg.norm(point - b) > 0.68 for b in boxes):
                points.append(point)
    paths = {0: (0.0, [])}
    visited = set()
    while len(paths) > len(visited):
        i = min((k for k in paths if k not in visited), key=lambda k: paths[k][0])
        if i == 1:
            return points[paths[i][1][0]]
        visited.add(i)
        for j, to in enumerate(points):
            if j in visited or not segment_clear(points[i], to, boxes):
                continue
            dist = paths[i][0] + np.linalg.norm(to - points[i])
            if j not in paths or dist < paths[j][0]:
                paths[j] = (dist, paths[i][1] + [j])
    return None


class Mission:
    actions = ACTIONS
    items = BOX_NAMES

    def __init__(self):
        self.queue = []
        self.history = deque(maxlen=32)
        self.memory = {}
        self.stamp = {}
        self.uid = 0
        self.current = None
        self.point = None
        self.route = None
        self.elapsed = self.dwell = self.retry = 0
        self.cmd = np.zeros(3)
        self.status = "待命"
        self.suspended = False
        self.reason = ""
        self.done = []
        self.target = None
        self.distance = None
        self.last_map = {}
        self.clock = 0.0
        self.ready = False
        self.first_person = False

    def note(self, message):
        self.history.append(f"{self.clock:.1f}s  {message}")

    def observe(self, observations, now):
        self.clock = now
        for name, xy in observations.items():
            p = np.array(xy, dtype=float)
            if name not in self.items or p.shape != (2,) or not np.isfinite(p).all():
                continue
            old = self.memory.get(name)
            self.memory[name] = (
                p if old is None or np.linalg.norm(old - p) > 0.18 else 0.5 * (p + old)
            )
            self.stamp[name] = now

    def stop(self, reason="已停止"):
        if self.queue:
            self.note("中断 " + self.queue[0] + " · " + reason)
        self.queue = []
        self.current = self.route = self.target = self.distance = None
        self.ready = False
        self.cmd[:] = 0
        self.status = reason
        self.reason = reason
        self.uid += 1

    def submit(self, steps, point=None):
        if point is None:
            if (
                not isinstance(steps, list)
                or not 1 <= len(steps) <= 10
                or any(not isinstance(x, str) or x not in self.actions for x in steps)
                or any(x.startswith("跟随") for x in steps[:-1])
            ):
                return False
        else:
            if len(point) != 2 or not all(
                math.isfinite(x) and abs(x) < 12 for x in point
            ):
                return False
            steps = ["指定位置"]
        self.stop("新指令")
        self.done = []
        self.queue = list(steps)
        self.point = point
        self.status = "执行中"
        self.reason = ""
        self.retry = 0
        self.suspended = False
        self.note("仿真已接收 " + " → ".join(steps))
        return True

    def advance(self, detail):
        name = self.queue.pop(0)
        self.done.append(name)
        self.note(f"{name} · {detail}")
        self.current = self.route = self.target = self.distance = None
        self.ready = False
        self.dwell = self.retry = 0
        self.cmd[:] = 0
        if not self.queue:
            self.status = "已完成"
        return ZERO

    def update(self, now, pos, yaw, speed, spin, phase):
        self.clock = now
        if phase != "riding":
            if self.queue and not self.suspended:
                self.note("姿态异常，暂停任务")
            self.suspended = True
            self.cmd[:] = 0
            if phase == "locked" and self.queue:
                self.stop("已失衡，请重置世界")
            return ZERO
        if not self.queue:
            return ZERO
        if self.suspended:
            self.suspended = False
            self.route = None
            self.dwell = 0
            self.note("重新站稳，按当前位置重新规划")
        name = self.queue[0]
        xy = np.asarray(pos)
        if not self.current:
            self.current = name
            self.elapsed = self.dwell = self.retry = 0
            self.target = None
            self.route = None
            self.last_map = {}
            self.last_move = -1.0
            self.docking = False
            self.yaw = yaw
            if name == "工作台":
                self.target = np.array([X + 0.88, 0])
                self.docking = np.linalg.norm(xy - [X + 0.34, 0]) < 0.32
            if name in MARKS:
                self.target = np.array(MARKS[name])
            if name == "指定位置":
                self.target = np.array(self.point)
            if name in ("前进", "后退"):
                self.target = xy + np.array([math.cos(yaw), math.sin(yaw)]) * (
                    1 if name == "前进" else -1
                )
            self.yaw += {
                "左转": math.pi / 2,
                "右转": -math.pi / 2,
                "转身": math.pi,
            }.get(name, 0)
            self.note("开始 " + name)
        self.elapsed += 0.02
        follow = name in FOLLOW
        if not follow and self.elapsed > 32:
            if self.retry:
                self.stop("超时未达标")
                return ZERO
            self.retry = 1
            self.route = None
            self.elapsed = self.dwell = 0
            self.note("超时，保留身体状态重试一次")
        if name == "等待":
            return self.advance("已等 2 秒") if self.elapsed >= 2 else ZERO
        boxes = [*self.memory.values(), np.array([X, 0.0])]
        if name == "工作台":
            if self.ready:
                return ZERO
            if self.docking:
                if any(
                    np.linalg.norm(z - [X + 0.64, 0]) < 0.7
                    for z in self.memory.values()
                ):
                    self.stop("工作台前有障碍")
                    return ZERO
                return park(self, xy, yaw, speed, spin)
        obj = name.removeprefix("看").removeprefix("跟随")
        approach = name in BOX_NAMES or follow
        if obj in BOX_NAMES:
            age = now - self.stamp.get(obj, -1e6)
            if self.first_person and age > 0.4:
                self.dwell = 0
                self.cmd[:2] = 0
                self.status = "转身寻找" + obj
                err = (
                    wrap(heading(self.memory[obj] - xy) - yaw)
                    if obj in self.memory
                    else 0
                )
                if age < 4 and abs(err) > 0.15:
                    self.cmd[2] = np.sign(err) * 0.55
                else:
                    self.cmd[2] = 0.48
                return self.cmd.copy()
            if age > (0.45 if follow else 2.0):
                self.cmd[:] = 0
                self.status = "等待重新观测"
                self.dwell = 0
                return ZERO
            if self.status == "等待重新观测" or self.status.startswith("转身寻找"):
                self.status = "执行中"
            v = self.memory[obj] - xy
            self.yaw = heading(v)
            if approach:
                # Track the last part of a drag too. Otherwise the stopping deadband
                # and a sub-threshold target shift can add up to a missed arrival.
                tolerance = 0.045 if np.linalg.norm(v) < 1.55 else 0.18
                if (
                    self.target is None
                    or np.linalg.norm(self.anchor - self.memory[obj]) > tolerance
                ):
                    if self.target is not None and now - self.last_move > 0.6:
                        self.note(obj + "移动，更新目标")
                        self.last_move = now
                    self.anchor = self.memory[obj].copy()
                    self.target = self.anchor - v / max(np.linalg.norm(v), 1e-5) * 0.93
                    self.route = None
                    self.dwell = 0
        velocity = np.zeros(3)
        desired = self.yaw
        distance = 0.0
        if self.target is not None:
            distance = float(np.linalg.norm(self.target - xy))
            self.distance = distance
            changed = any(
                k not in self.last_map or np.linalg.norm(self.last_map[k] - p) > 0.16
                for k, p in self.memory.items()
            )
            if (
                changed
                or self.route is None
                or (np.linalg.norm(self.route - xy) < 0.21 and distance > 0.3)
            ):
                self.route = waypoint(xy, self.target, boxes)
                self.last_map = {k: v.copy() for k, v in self.memory.items()}
                if self.route is None:
                    if self.status != "路径受阻":
                        self.note("路径受阻，等待障碍移开")
                    self.status = "路径受阻"
                    self.cmd[:] = 0
                    self.dwell = 0
                    return ZERO
                self.status = "执行中"
                if not np.array_equal(self.route, self.target):
                    self.note("检测到障碍，增加绕行点")
            delta = self.route - xy
            remaining = np.linalg.norm(delta)
            if remaining > 0.16:
                direction = heading(delta)
                if remaining > 0.55 and name != "后退":
                    desired = direction
                elif not approach:
                    desired = yaw
                c, s = math.cos(yaw), math.sin(yaw)
                forward, lateral = np.array([[c, s], [-s, c]]) @ delta
                velocity[:2] = np.clip([forward, lateral], [-0.24, -0.26], [0.55, 0.26])
                if abs(wrap(desired - yaw)) > 0.9:
                    velocity[:2] = 0
            elif not approach:
                desired = yaw
        error = wrap(desired - yaw)
        if abs(error) > 0.105:
            velocity[2] = np.sign(error) * np.clip(abs(error) * 1.3, 0.2, 0.62)
        self.cmd += np.clip(velocity - self.cmd, -0.035, 0.035)
        inside = (
            distance < 0.23
            and abs(error) < 0.19
            and speed < 0.18
            and abs(spin) < 0.26
            and np.linalg.norm(self.cmd) < 0.06
        )
        if obj in BOX_NAMES:
            inside &= now - self.stamp[obj] < 0.45
            if approach:
                inside &= 0.64 < np.linalg.norm(self.memory[obj] - xy) < 1.2
        self.dwell = self.dwell + 0.02 if inside else 0.0
        if follow:
            self.status = "跟随中 · 已停稳" if self.dwell >= 0.4 else "跟随中"
            return self.cmd.copy()
        if self.dwell >= 0.4:
            if name == "工作台":
                self.docking = True
                self.dwell = 0
                self.note("靠近工作台，调整双脚位置")
                return ZERO
            detail = (
                f"误差 {distance:.2f} m，已停稳"
                if self.target is not None
                else f"朝向误差 {abs(math.degrees(error)):.1f}°"
            )
            return self.advance(detail)
        return self.cmd.copy()
