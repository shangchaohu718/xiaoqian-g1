"""Room-aware navigation. Static geometry is known. Movable items enter only through the eye."""

import math

import numpy as np
from home_layout import (
    DEST,
    DIV,
    EXTRA,
    ITEMS,
    LOOK,
    ROOMS,
    SCANS,
    free,
    room,
    route,
)
from home_loop import SupervisedMission
from map_archive import MAP_JOBS
from world_plan import ACTIONS, ZERO, heading, wrap
from world_station import DOCK, X, park

HOME_ACTIONS = tuple(dict.fromkeys((*ACTIONS, *EXTRA)))
FIXED = ("等待", "转身", "左转", "右转")


class HomeMission(SupervisedMission):
    actions = (*HOME_ACTIONS, *MAP_JOBS.values())
    items = ITEMS

    def __init__(self, experience=None):
        super().__init__(experience)
        self.path = []
        self.visited = []
        self.misses = {}
        self.lost = {}
        self.prev_room = None
        self.scanned = []
        self.search = []
        self.clock = 0
        self.active_scan = False
        self.candidates = {}
        self.hints = {}

    def submit(self, steps, point=None, *, supervised=False):
        if point is not None and (len(point) != 2 or not free(point, 0.33)):
            return False
        if not super().submit(steps, point):
            return False
        self.supervised = supervised
        return True

    def stop(self, reason="已停止"):
        self.path = []
        super().stop(reason)

    def observe_eye(self, eye, now, phase):
        if phase != "riding":
            return
        data = {
            n: v[:2]
            for n, v in eye.visible.items()
            if n in ITEMS and 0.28 < v[2] < 0.82
        }
        for n, point in list(data.items()):
            if n in self.memory and np.linalg.norm(point - self.memory[n]) > 0.48:
                prior, t = self.candidates.get(n, (point, now))
                if np.linalg.norm(point - prior) > 0.34:
                    t = now
                self.candidates[n] = (point, t)
                if now - t < 0.14:
                    del data[n]
            else:
                self.candidates.pop(n, None)
        for n in list(self.candidates):
            if n not in eye.visible:
                self.candidates.pop(n)
        for name in list(self.memory):
            if name in eye.regions or not eye.cleared(self.memory[name]):
                self.misses.pop(name, None)
                continue
            since = self.misses.setdefault(name, now)
            if now - since < 0.4:
                continue
            previous = room(self.memory.pop(name))
            self.lost[name] = previous
            self.stamp.pop(name)
            self.misses.pop(name, None)
            self.note(f"{previous}的原位置已空，清除{name}旧坐标")
        for n, pos in data.items():
            prev = self.memory.get(n)
            if prev is None:
                action = "重新找到" if self.lost.pop(n, None) else "发现"
                self.note(f"{action}{n} · {room(pos)}")
            elif room(pos) != room(prev):
                self.note(f"{n}移到{room(pos)}")
        super().observe(data, now)

    def begin(self, name, xy, yaw):
        self.current = name
        self.elapsed = self.dwell = 0.0
        self.cmd[:] = 0
        self.distance = self.target = None
        self.path = []
        self.unconfirmed_since = None
        self.anchor = None
        self.docking = False
        self.scanning = False
        self.last_map = {}
        self.next_plan = 0.0
        self.active_scan = False
        self.search = []
        self.face = None
        self.follow = name.startswith("跟随")
        obj = name.removeprefix("看").removeprefix("跟随")
        self.obj = obj if obj in ITEMS else None
        self.last_detour = -10
        self.note("开始 " + name)
        if self.obj:
            hint = self.hints.get(obj)
            if hint and obj not in self.memory and obj not in self.lost:
                self.note(f"上次在{hint}见过{obj}，先去复查")
            self.search = sorted(
                ROOMS,
                key=lambda k: (
                    k == self.lost.get(obj),
                    bool(hint) and k != hint,
                    k != room(xy),
                    np.linalg.norm(xy - ROOMS[k]),
                ),
            )
        elif name in SCANS:
            self.search = [SCANS[name]]
        elif name == "工作台":
            self.dock = DOCK.copy()
            self.target = np.array([X + 0.88, self.dock[1]])
            self.docking = np.linalg.norm(xy - self.dock) < 0.29
        elif name == "指定位置":
            self.target = np.array(self.point)
        elif name in ("前进", "后退"):
            self.target = xy + np.array([math.cos(yaw), math.sin(yaw)]) * (
                1 if name == "前进" else -1
            )
        else:
            self.target = np.array(DEST[name])
            if name in LOOK:
                self.face = np.array(LOOK[name])

    def blocked(self, now):
        if self.status != "路径受阻":
            self.blocked_at = now
            self.note("路径受阻，等待障碍移开")
        self.status = "路径受阻"
        self.cmd[:] = 0
        self.dwell = 0
        self.next_plan = now + 0.55
        if now - self.blocked_at > 9:
            self.stop("通道或目标被占用")
        return ZERO

    def approach(self, xy, point):
        # Prefer the nearest reachable side. Never choose a standoff through a wall.
        theta = heading(xy - point)
        angles = (0, 0.55, -0.55, 1.1, -1.1, 1.7, -1.7, 2.3, -2.3, math.pi)
        for angle in angles:
            delta = 0.94 * np.array([math.cos(theta + angle), math.sin(theta + angle)])
            end = point + delta
            if not free(end, 0.45) or not free(point + 0.55 * delta, 0.08):
                continue
            if any(
                k != self.obj and np.linalg.norm(z - end) < 0.72
                for k, z in self.memory.items()
            ):
                continue
            if route(xy, end, self.memory.values()):
                return end
        return None

    def turn_scan(self, xy, yaw, spin):
        self.cmd[:2] = 0.0
        self.cmd[2] = 0.58
        self.sweep += wrap(yaw - self.prev_yaw)
        self.prev_yaw = yaw
        if self.sweep < 2 * math.pi - 0.10:
            return self.cmd.copy()
        area = self.search.pop(0)
        if area not in self.scanned:
            self.scanned.append(area)
        self.target = None
        self.scanning = self.active_scan = False
        self.cmd[:] = 0
        self.dwell = 0
        if self.current in SCANS:
            return self.advance("完成一圈观察")
        self.note(area + "未找到" + self.obj)
        return ZERO

    def update(self, now, pos, yaw, speed, spin, phase):
        if self.pending:
            return self.wait_for_decision(now, phase)
        self.clock = now
        xy = np.array(pos)
        area = room(xy)
        if area != self.prev_room and abs(xy[0] - DIV) > 0.18:
            self.note("进入" + area)
            if area not in self.visited:
                self.visited.append(area)
            self.prev_room = area
        if phase != "riding" or not self.queue or self.queue[0] in FIXED:
            self.path = []
            return super().update(now, pos, yaw, speed, spin, phase)
        if self.suspended:
            self.suspended = False
            self.current = None
            self.note("站稳后重新规划")
        name = self.queue[0]
        if not self.current:
            self.begin(name, xy, yaw)
        self.elapsed += 0.02
        if not self.follow and self.elapsed > 125:
            self.stop("室内任务超时")
            return ZERO
        if self.ready:
            return ZERO
        if self.docking:
            if any(
                np.linalg.norm(z - [X + 0.64, self.dock[1]]) < 0.7
                for z in self.memory.values()
            ):
                self.stop("工作台前有障碍")
                return ZERO
            return park(self, xy, yaw, speed, spin, self.dock)
        changed = keys_changed(self.memory, self.last_map)
        if changed:
            self.next_plan = 0.0
        if self.status == "路径受阻" and now < self.next_plan:
            return ZERO
        obj = self.obj
        if obj and obj in self.memory:
            point = self.memory[obj]
            if (
                self.anchor is None
                or self.target is None
                or np.linalg.norm(self.anchor - point) > 0.12
                or self.active_scan
            ):
                if self.active_scan:
                    self.note("锁定" + obj + "，更新路线")
                self.scanning = self.active_scan = False
                self.face = point
                self.unconfirmed_since = None
                self.path = []
                self.target = self.approach(xy, point)
                if self.target is None:
                    return self.blocked(now)
                self.dwell = 0
                self.anchor = point.copy()
            self.face = point
            if name.startswith("看") and now - self.stamp[obj] < 0.28:
                self.target = xy
                self.path = []
        elif obj or name in SCANS:
            if self.anchor is not None:
                self.search = sorted(
                    ROOMS,
                    key=lambda k: (
                        k == self.lost.get(obj),
                        np.linalg.norm(xy - ROOMS[k]),
                    ),
                )
                self.target = self.anchor = self.face = None
                self.path = []
                self.dwell = 0
            if not self.search:
                self.stop("已巡视三个房间，没有找到" + str(obj))
                return ZERO
            if self.scanning:
                return self.turn_scan(xy, yaw, spin)
            if not self.active_scan:
                self.active_scan = True
                self.target = np.array(ROOMS[self.search[0]])
                self.note("去" + self.search[0] + ("找" + obj if obj else "观察"))
        self.distance = dist = float(np.linalg.norm(self.target - xy))
        if dist > 0.2 and (not self.path or changed):
            self.path = route(xy, self.target, self.memory.values())
            self.last_map = {k: v.copy() for k, v in self.memory.items()}
            if not self.path and (self.active_scan or name in ROOMS):
                # The room is the destination, so an occupied centre can be bypassed.
                for offset in ((0, -0.8), (0, 0.8), (-0.86, 0), (0.86, 0)):
                    alt = (
                        np.array(ROOMS[self.search[0] if self.active_scan else name])
                        + offset
                    )
                    self.path = route(xy, alt, self.memory.values())
                    if self.path:
                        self.target = alt
                        self.note("中心被占用，改用邻近观察点")
                        break
            if not self.path:
                return self.blocked(now)
            if len(self.path) > 1 and now - self.last_detour > 2:
                self.last_detour = now
                self.note(f"绕行 · 经 {len(self.path) - 1} 个中间点")
        self.status = "前往" + self.search[0] if self.active_scan else "执行中"
        while len(self.path) > 1 and np.linalg.norm(xy - self.path[0]) < 0.17:
            self.path.pop(0)
        delta = (self.path[0] if self.path and dist > 0.20 else self.target) - xy
        remaining = float(np.linalg.norm(delta))
        velocity = np.zeros(3)
        facing = heading(self.face - xy) if self.face is not None else yaw
        desired = facing
        tolerance = 0.15
        if remaining > tolerance and dist > tolerance:
            if remaining > 0.49 and name != "后退":
                desired = heading(delta)
            elif dist > 0.5:
                desired = yaw
            c, s = math.cos(yaw), math.sin(yaw)
            velocities = np.array([[c, s], [-s, c]]) @ delta
            if abs(wrap(desired - yaw)) < 0.83:
                velocity[:2] = np.clip(1.2 * velocities, [-0.24, -0.25], [0.54, 0.25])
        error = wrap(desired - yaw)
        if abs(error) > 0.105:
            velocity[2] = np.sign(error) * np.clip(abs(error) * 1.4, 0.2, 0.61)
        self.cmd += np.clip(velocity - self.cmd, -0.033, 0.033)
        steady = (
            dist < 0.22
            and abs(error) < 0.18
            and speed < 0.18
            and abs(spin) < 0.28
            and np.linalg.norm(self.cmd) < 0.06
        )
        if obj and not self.active_scan:
            steady &= now - self.stamp[obj] < 0.33
            if not name.startswith("看"):
                steady &= 0.61 < np.linalg.norm(xy - self.face) < 1.25
            if dist < 0.25 and now - self.stamp[obj] > 1.8 and abs(error) < 0.18:
                self.status = "等待视野恢复"
                if self.unconfirmed_since is None:
                    self.unconfirmed_since = now
                if now - self.unconfirmed_since > 4:
                    self.stop(obj + "被遮挡，未能确认")
                    return ZERO
            else:
                self.unconfirmed_since = None
        self.dwell = self.dwell + 0.02 if steady else 0.0
        if self.dwell >= 0.4:
            self.path = []
            if self.active_scan:
                self.scanning = True
                self.prev_yaw = yaw
                self.sweep = 0.0
                self.status = "环视" + area
                self.note(self.status)
            elif name == "工作台":
                self.docking = True
                self.dwell = 0
                self.note("调整工作台站姿")
            elif self.follow:
                self.status = "跟随中 · 已停稳"
            else:
                return self.advance(
                    ("" if name == area else area + " · ")
                    + f"已停稳，误差 {dist:.2f} m"
                )
            return ZERO
        return self.cmd.copy()


def keys_changed(current, old):
    return current.keys() != old.keys() or any(
        np.linalg.norm(v - old[k]) > 0.17 for k, v in current.items()
    )
