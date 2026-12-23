"""Single-owner simulation clock. JSON operations on stdin, shared RGB frame on mmap."""

import json
import math
import mmap
import queue
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
from home_layout import SURVEY, room
from home_loop import Experience
from home_memory import STORE, SpatialMemory
from home_plan import HomeMission
from map_archive import MAP_JOBS, archive, photo
from world_body import Body
from world_camera import Camera, H, W, project, unproject
from world_frames import EYE_OFFSET, FRAME_BYTES
from world_plan import MARKS, ZERO, Mission
from world_radar import Radar

RESET_OPS = ("reset",)


class World:
    def __init__(self, home=False, memory_path=None):
        self.memory_path = memory_path
        self.experience = Experience(
            Path(memory_path).with_name("indoor-outcomes.json")
            if home and memory_path
            else None
        )
        self.spatial = SpatialMemory(memory_path if home else None)
        self.home = home
        self.radar = Radar()
        self.survey_rooms = []
        self.survey_seen = {}
        self.b = Body(home)
        self.camera = Camera(self.b)
        self.plan = HomeMission(self.experience) if self.home else Mission()
        self.plan.first_person = True
        if self.home:
            self.spatial.begin(self.plan)
        self.paused = False
        self.manual = ZERO
        self.expires = 0
        self.speed = 0.0
        self.epoch = 1
        self.phase = "riding"
        self.last_drag = 0.0

    def handle(self, req):
        op = req.get("op")
        b, p = self.b, self.plan
        now = time.monotonic()
        if op in RESET_OPS:
            self.radar.close()
            self.radar = Radar()
            self.survey_rooms.clear()
            self.survey_seen.clear()
            b.reset()
            self.plan = HomeMission(self.experience) if self.home else Mission()
            self.plan.first_person = True
            if self.home:
                self.spatial.flush()
                self.spatial = SpatialMemory(self.memory_path)
                self.spatial.begin(self.plan)
            self.plan.note("手动重置世界")
            self.epoch += 1
            self.speed = 0.0
            self.camera.cam.lookat[:] = [0.8, 0.25, 0.24]
            self.camera.zoom = self.camera.cam.distance = 7.3
            self.camera.cam.elevation = -41
            self.camera.eye.frame_time = -1
            if self.home:
                self.camera.zoom = self.camera.cam.distance = 11.0
            self.manual = ZERO
            self.paused = False
            self.phase = "riding"
            return
        if op == "pause":
            self.paused = not self.paused
            b.drag = None
            self.expires = 0
            return
        if op == "release":
            b.drag = None
            return
        if op == "stop":
            self.radar.close()
            p.stop()
            b.drag = None
            self.expires = 0
            return
        if op == "zoom":
            cam = self.camera
            cam.zoom = float(
                np.clip(
                    cam.zoom + float(req["delta"]), 4.8, 13.0 if self.home else 10.0
                )
            )
            return
        if op == "drag":
            pos = unproject(self.camera.matrix, *req["uv"], 0.44)
            if (
                pos is not None
                and np.all(np.abs(pos[:2]) < 9)
                and req["box"] in b.props
            ):
                b.drag = (b.props[req["box"]], pos)
                self.last_drag = now
            return
        if b.phase == "locked":
            p.note("无法继续，请手动重置世界")
            return
        if op == "review" and self.home:
            if (
                req.get("epoch") == self.epoch
                and req.get("id") == p.uid
                and p.pending
                and not p.resolve(req.get("serial"), req.get("choice"))
            ):
                p.note("拒绝过期或无效的决策")
            return
        if op == "push":
            if not self.paused and b.tick > 40 and b.phase == "riding":
                if "stroke" in req:
                    a, z = [
                        unproject(self.camera.matrix, *uv, 0.9) for uv in req["stroke"]
                    ]
                    if a is None or z is None:
                        return
                    dx, dy = (z - a)[:2]
                    length = math.hypot(dx, dy)
                    if length < 0.05:
                        return
                    b.push(min(length * 310, 430), math.atan2(dy, dx) - b.yaw)
                else:
                    b.push(430 if req.get("strong") else 105)
                p.note("施加短时外力")
            return
        if op == "move":
            if not self.paused:
                if p.queue:
                    p.stop("手动接管")
                self.manual = tuple(
                    np.clip(req["v"], [-0.25, -0.26, -0.6], [0.55, 0.26, 0.6])
                )
                self.expires = now + 0.23
            return
        if op == "map_job" and self.home:
            try:
                mode = req["mode"]
                path = archive(req["map"])
                index = req.get("index")
                if mode == "view" and (
                    type(index) is not int
                    or index < 0
                    or not photo(path, index).is_file()
                ):
                    raise ValueError("无效拍摄点")
                task = MAP_JOBS[mode]
            except (KeyError, TypeError, ValueError) as exc:
                p.note("未接收地图任务 · " + str(exc))
                return
            if p.submit([task]):
                self.radar.request = (
                    p.uid,
                    {"map": path.name, "mode": mode, "index": index},
                )
                self.expires = 0
                if self.paused:
                    p.note("世界已暂停，点「继续」才会执行")
            return
        if op == "plan":
            if self.home:
                steps = req.get("steps")
                if isinstance(steps, list) and any(
                    s in MAP_JOBS.values() for s in steps
                ):
                    p.note("需要选择已保存的地图")
                    return
                accepted = p.submit(steps, supervised=req.get("supervised") is True)
            else:
                accepted = p.submit(req.get("steps"))
            if not accepted:
                p.note("未接收 · 不支持的技能或顺序")
            else:
                if self.home and p.supervised and req.get("confirm"):
                    p.offer("核对计划", " → ".join(p.queue), ["继续"])
                if self.paused:
                    p.note("世界已暂停，点「继续」才会执行")
            self.expires = 0
        if op == "goto":
            pos = unproject(self.camera.matrix, *req["uv"], 0.0)
            if pos is None or not p.submit([], pos[:2].tolist()):
                p.note("目标超出场地")
            self.expires = 0

    def survey_report(self):
        if not self.survey_rooms:
            return ""
        labels = "、".join(self.survey_rooms)
        seen = "、".join(f"{k}（{v}）" for k, v in self.survey_seen.items())
        return f"经过 {len(self.survey_rooms)} 个房间，{labels}。" + (
            "相机识别到" + seen + "。" if seen else "相机暂未确认地面物品。"
        )

    def state(self):
        b, p, c = self.b, self.plan, self.camera
        d = b.data
        return {
            **(
                {
                    "room": room(d.qpos),
                    "radar": {**self.radar.view, "labels": self.spatial.labels()}
                    if self.radar.view
                    else {},
                    "prior": self.spatial.prior,
                    "objects": self.spatial.current,
                    "memory_warning": self.spatial.warning or self.experience.warning,
                    "review": p.pending,
                    "supervised": p.supervised,
                    "experience": self.experience.rows[-8:],
                    "survey_report": self.survey_report(),
                    "visited": p.visited,
                    "scanned": p.scanned,
                    "lost": p.lost,
                    "places": {name: room(pt) for name, pt in p.memory.items()},
                    "feet": project(c.matrix, (*d.qpos[:2], 0.02)),
                    "path": [project(c.matrix, (*v, 0.02)) for v in p.path],
                }
                if self.home
                else {}
            ),
            "epoch": self.epoch,
            "t": round(d.time, 3),
            "phase": b.phase,
            "problem": "失去平衡" if b.phase == "locked" else "",
            "paused": self.paused,
            "pos": d.qpos[:3].round(3).tolist(),
            "yaw": round(math.degrees(b.yaw), 1),
            "torso": project(c.matrix, d.xpos[b.pelvis]),
            "landmarks": {
                k: project(c.matrix, (*v, 0))
                for k, v in (
                    {
                        "客厅": (-0.35, 2.7),
                        "书房": (3.6, 2.94),
                        "储物间": (4.16, -2.8),
                        "起点": (0, 0),
                    }
                    if self.home
                    else MARKS
                ).items()
            },
            "goal": project(c.matrix, (*p.target, 0)) if p.target is not None else None,
            "boxes": c.pixels,
            "view": c.eye.regions,
            "visible": {n: v.round(3).tolist() for n, v in c.eye.visible.items()},
            "hands": None,
            "seen": {
                n: [*v.round(2).tolist(), round(d.time - p.stamp[n], 2)]
                for n, v in p.memory.items()
            },
            "speed": round(self.speed, 2),
            "done": p.done,
            "steps": p.queue,
            "status": p.status,
            "events": list(p.history),
            "id": p.uid,
            "dist": None if p.distance is None else round(p.distance, 2),
            "mode": "walk",
        }

    def step(self):
        b, p = self.b, self.plan
        d = b.data
        now = time.monotonic()
        if b.drag and now - self.last_drag > 1.5:
            b.drag = None
        phase = b.phase
        if phase != self.phase:
            p.note("失去平衡，请重置世界")
            self.phase = phase
            p.stop("步行已中止")
            self.expires = 0
        if self.home and p.pending:
            command = p.wait_for_decision(d.time, phase)
        elif self.home and p.queue and p.queue[0] in (SURVEY, *MAP_JOBS.values()):
            # The operator report is separate from the range-only planner.
            if self.radar.owner != p.uid:
                self.survey_rooms.clear()
                self.survey_seen.clear()
                self.spatial.start_scan(d.qpos[:2], b.yaw)
            area = room(d.qpos)
            if area not in self.survey_rooms:
                self.survey_rooms.append(area)
            if area not in p.visited:
                p.visited.append(area)
            try:
                initial = self.radar.owner != p.uid or not self.radar.view
                command = self.radar.update(b, p, phase, self.camera.eye)
                if initial and self.radar.view.get("match"):
                    # Only for display of RGB-D room labels in the restored frame.
                    self.spatial.restore_labels(self.radar.folder)
                    x, y, a = self.radar.view["pose"]
                    angle = b.yaw - a
                    c, s = math.cos(angle), math.sin(angle)
                    self.spatial.anchor = (
                        d.qpos[:2] - np.array([c * x - s * y, s * x + c * y]),
                        angle,
                    )
                if self.radar.view.get("saved"):
                    self.spatial.finish(self.radar.view["saved"])
                    p.note(self.survey_report())
            except (OSError, ValueError) as exc:
                command = self.radar.stop(p, f"雷达服务异常 {exc}")
        else:
            if self.radar.owner is not None:
                self.radar.close()
            command = p.update(
                d.time,
                d.qpos[:2],
                b.yaw,
                np.linalg.norm(d.qvel[:2]),
                d.qvel[5],
                phase,
            )
        if now < self.expires:
            command = self.manual
        b.step(command)

    def render(self, detect):
        cam = self.camera
        image = cam.render(detect)
        if detect and self.home:
            self.plan.observe_eye(cam.eye, self.b.data.time, self.b.phase)
            self.spatial.recording = (
                self.radar.owner is not None and self.radar.owner == self.plan.uid
            )
            self.spatial.observe(self.plan, cam.eye, self.b.data.time, self.b.phase)
            if self.radar.owner is not None and self.radar.owner == self.plan.uid:
                for name, stamp in self.plan.stamp.items():
                    if stamp == self.b.data.time:
                        self.survey_seen[name] = room(self.plan.memory[name])
        elif detect:
            self.plan.observe(cam.last, self.b.data.time)
        return image


def main(path):
    requests = queue.SimpleQueue()

    def reader():
        for line in sys.stdin:
            requests.put(json.loads(line))
        requests.put({"op": "exit"})

    threading.Thread(target=reader, daemon=True).start()
    with open(path, "r+b") as f, mmap.mmap(f.fileno(), 0) as buf:
        world = World("--home" in sys.argv, STORE)
        seq = 0

        def publish():
            nonlocal seq
            seq += 2
            frame = world.render(seq % 4 == 2 or world.camera.eye.frame_time < 0)
            struct.pack_into("Q", buf, 0, seq - 1)
            buf[8 : 8 + W * H * 3] = memoryview(frame).cast("B")
            buf[EYE_OFFSET:FRAME_BYTES] = memoryview(world.camera.eye.image).cast("B")
            struct.pack_into("Q", buf, 0, seq)
            packet = world.state()
            packet["seq"] = seq
            print(
                "@world " + json.dumps(packet, ensure_ascii=False, allow_nan=False),
                flush=True,
            )

        try:
            publish()
            deadline = start = time.monotonic()
            tick = world.b.tick
            while True:
                change = False
                while not requests.empty():
                    req = requests.get()
                    if req.get("op") == "exit":
                        return
                    world.handle(req)
                    if req.get("op") in RESET_OPS:
                        deadline = start = time.monotonic()
                        tick = world.b.tick
                        publish()
                    change = True
                if world.paused:
                    if change:
                        publish()
                    time.sleep(0.02)
                    deadline = start = time.monotonic()
                    tick = world.b.tick
                    continue
                world.step()
                now = time.monotonic()
                if now - start >= 1:
                    world.speed = (world.b.tick - tick) * 0.02 / (now - start)
                    tick = world.b.tick
                    start = now
                if world.b.tick % 2 == 0:
                    publish()
                deadline += 0.02
                lag = deadline - time.monotonic()
                if lag > 0:
                    time.sleep(lag)
                elif lag < -0.08:
                    deadline = time.monotonic()
        finally:
            world.spatial.flush()
            world.radar.close()
            world.camera.close()


if __name__ == "__main__":
    main(sys.argv[1])
