"""Private range-only bridge. DimOS runs in its own environment off the physics clock."""

import io
import json
import math
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
from map_archive import FORMAT, archive, photo
from PIL import Image
from radar_scan import measure
from world_plan import ZERO, wrap

HERE = Path(__file__).resolve().parent


class Radar:
    def __init__(self):
        self.view = {}
        self.sock = self.proc = None
        self.owner = None
        self.request = None

    def start(self, p):
        self.close()
        self.view = {}
        job = self.request[1] if self.request and self.request[0] == p.uid else {}
        self.request = None
        self.mode = job.get("mode", "explore")
        self.folder = archive(job["map"]) if job else None
        self.sock, child = socket.socketpair()
        with child:
            self.proc = subprocess.Popen(
                [
                    str(HERE / "radar.sh"),
                    str(HERE / "radar_nav.py"),
                    str(child.fileno()),
                    json.dumps(job),
                ],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
        self.sock.setblocking(False)
        self.photos = {}
        self.pano = None if not job else -math.inf
        self.owner = p.uid
        self.buffer = bytearray()
        self.pending = False
        self.saving = False
        self.sent = self.received = -1
        self.since = time.monotonic()
        self.start_time = p.clock
        self.last_progress = p.clock
        self.last_goal = None
        self.best = math.inf
        self.hold = 0
        p.current = p.queue[0]
        p.status = "启动 DimOS"
        if job:
            p.status = "正在重定位"
            p.note("载入历史地图 · 三次扫描一致后才可移动")
        else:
            p.note("从当前位置建图 · 回程目标为本次扫描原点")

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
            try:
                self.proc.wait(0.15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        self.owner = None

    def stop(self, p, why):
        self.close()
        p.stop(why)
        return ZERO

    def update(self, b, p, phase, eye=None):
        now = p.clock = b.data.time
        if phase != "riding":
            return self.stop(p, "姿态异常，停止雷达导航")
        if self.owner != p.uid:
            self.start(p)
        if self.pending:
            try:
                data = self.sock.recv(65536)
                if not data:
                    return self.stop(p, "DimOS 服务中断，请查看运行日志")
                self.buffer.extend(data)
            except BlockingIOError:
                pass
            if self.buffer.endswith(b"\n"):
                self.pending = False
                result = json.loads(self.buffer)
                self.buffer.clear()
                if "failure" in result:
                    return self.stop(p, result["failure"])
                if result.get("aligning"):
                    return ZERO
                if self.folder and not self.view:
                    p.note(f"完成三次重定位复核 · 点云匹配 {result['match']:.3f}")
                    if self.mode == "locate":
                        self.view = result
                        self.view["complete"] = True
                        self.close()
                        return p.advance("已在历史地图中定位 · 保持原地")
                if "saved" in result:
                    out = Path(result["saved"])
                    if self.folder:
                        import shutil

                        for old in self.folder.glob("eye-*.jpg"):
                            shutil.copyfile(old, out / old.name)
                    for index, jpeg in self.photos.items():
                        photo(out, index).write_bytes(jpeg)
                    if self.photos or self.folder:
                        if not all(
                            photo(out, i).is_file() for i in range(self.view["views"])
                        ):
                            return self.stop(p, "地图已保存，但相机关键帧不完整")
                        (out / "views.ready").write_text(FORMAT)
                    self.view.update(result)
                    self.close()
                    return p.advance(
                        f"已回到扫描原点附近 · 观测 {self.view['area']:.1f} m² · 点云已保存"
                    )
                if (
                    self.picture is not None
                    and self.mode != "view"
                    and result["views"] > self.view.get("views", 0)
                    and (
                        not self.folder
                        or self.view
                        or not photo(self.folder, result["views"] - 1).exists()
                    )
                ):
                    buf = io.BytesIO()
                    Image.fromarray(self.picture).save(buf, "JPEG", quality=90)
                    self.photos[result["views"] - 1] = buf.getvalue()
                self.received = self.sent
                self.view = result
                if result["error"]:
                    return self.stop(p, result["error"])
                if result["goal"] is None and self.last_goal is not None:
                    self.last_goal = None
                    p.note("这一处暂不可达，重新选点")
                if result["goal"] != self.last_goal:
                    self.last_goal = result["goal"]
                    self.last_progress = now
                    self.best = math.inf
                    p.note(
                        "雷达导航 · 返回选中的拍摄点"
                        if self.mode == "view"
                        else "没有新的可达前沿，沿已建地图返航"
                        if result["returning"]
                        else f"DimOS 选择探索点 {result['goals'] + 1} · 已观测 {result['area']:.1f} m²"
                    )
            elif time.monotonic() - self.since > 30:
                return self.stop(p, "雷达服务超时")
        if not self.pending and now - self.sent >= 0.099:
            self.sent = now
            self.since = time.monotonic()
            self.pending = True
            if self.hold >= 0.55 and self.mode == "view":
                self.view["complete"] = True
                self.close()
                return p.advance(
                    f"已停稳，距拍摄点约 {p.distance:.2f} m · 请核对实时画面"
                )
            if self.hold >= 0.55:
                self.saving = True
                self.sock.sendall(b"F")
                p.status = "保存地图"
            else:
                if eye and eye.frame_time != now:
                    eye.read(b.data)
                self.picture = eye.image.copy() if eye else None
                scan = measure(b.model, b.data, b.data.qpos[:2], b.yaw, b.pelvis)
                self.sock.sendall(b"S" + scan.tobytes())
        v = self.view
        if self.saving or not v or now - self.received > 0.32 or not v.get("path"):
            p.cmd[:] = 0
            self.hold = 0
            return ZERO
        if now - self.start_time > 260:
            return self.stop(p, "自主探索超时")
        x, y, yaw = v["pose"]
        if self.pano is None:
            self.pano = yaw
        if yaw - self.pano < 2 * math.pi - 0.13:
            p.status = "环视采集 · 视觉记忆"
            self.last_progress = now
            p.cmd[:2] = 0
            p.cmd[2] = min(0.53, p.cmd[2] + 0.032)
            return p.cmd.copy()
        self.pano = -math.inf
        path = np.array(v["path"])
        p.distance = math.dist([x, y], v["goal"])
        remaining = (
            math.dist(path[0], [x, y])
            + np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        )
        if remaining < self.best - 0.12:
            self.best = remaining
            self.last_progress = now
        if now - self.last_progress > 14:
            return self.stop(p, "雷达路线受阻，已停车")
        p.status = (
            "返回拍摄点"
            if self.mode == "view"
            else "雷达返航"
            if v["returning"]
            else f"自主探索 · 第 {v['goals'] + 1} 个目标"
        )
        dx, dy = path[0] - [x, y]
        length = math.hypot(dx, dy)
        error = wrap(math.atan2(dy, dx) - yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        cmd = np.zeros(3)
        if not v["returning"] or p.distance > 0.145:
            if length > 0.47 and abs(error) > 0.115:
                cmd[2] = np.sign(error) * np.clip(1.35 * abs(error), 0.2, 0.59)
            if abs(error) < 0.78 or length <= 0.47:
                cmd[:2] = np.clip(
                    1.25 * np.array([c * dx + s * dy, c * dy - s * dx]),
                    [-0.23, -0.24],
                    [0.52, 0.24],
                )
            self.hold = 0
        elif self.mode == "view" and abs(delta := wrap(v["target_yaw"] - yaw)) > 0.10:
            self.hold = 0
            cmd[2] = np.sign(delta) * np.clip(1.4 * abs(delta), 0.19, 0.57)
        elif (
            not np.any(p.cmd)
            and np.linalg.norm(b.data.qvel[:2]) < 0.17
            and abs(b.data.qvel[5]) < 0.28
        ):
            self.hold += 0.02
        p.cmd += np.clip(cmd - p.cmd, -0.033, 0.033)
        return p.cmd.copy()
