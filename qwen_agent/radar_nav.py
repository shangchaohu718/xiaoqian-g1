"""Reachable DimOS wavefront goals and routing on observed free cells only."""

import math

import numpy as np
from dimos.msgs.geometry_msgs.Pose import Pose
from dimos.msgs.geometry_msgs.Vector3 import Vector3
from dimos.msgs.nav_msgs.OccupancyGrid import OccupancyGrid
from dimos.navigation.experimental.frontier_exploration.wavefront_frontier_goal_selector import (
    WavefrontFrontierExplorer,
)
from map_archive import FORMAT, MAPS, archive, photo
from radar_scan import RANGE, XY
from radar_slam import CELL, MID, SIDE, ScanMap, cell, metric
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class Survey:
    def __init__(self):
        self.map = ScanMap()
        self.origin = np.zeros(2)
        self.target_yaw = None
        self.explorer = WavefrontFrontierExplorer(
            min_frontier_perimeter=0.48, safe_distance=0.45, lookahead_distance=2.0
        )
        self.goal = None
        self.path = []
        self.visited = []
        self.avoided = []
        self.candidates = []
        self.returning = False
        self.failure = ""
        self.rejected = 0
        self.blocked = 0

    def frontiers(self):
        grid = self.map.grid.reshape(SIDE // 2, 2, SIDE // 2, 2).max((1, 3))
        y, x = np.nonzero(grid >= 0)
        x0, y0 = x.min() - 2, y.min() - 2
        costmap = OccupancyGrid(
            grid=grid[y0 : y.max() + 3, x0 : x.max() + 3].copy(),
            resolution=CELL * 2,
            origin=Pose(
                float((2 * x0 - MID) * CELL), float((2 * y0 - MID) * CELL), 0.0
            ),
            frame_id="map",
        )
        pos = Vector3(*map(float, self.map.pose[:2]), 0.0)
        detected = self.explorer.detect_frontiers(pos, costmap)
        return np.array([[f.x, f.y] for f in detected]).reshape(-1, 2)

    def graph(self):
        g = self.map.grid
        gap = ndimage.distance_transform_edt(g != 100) * CELL
        free = (
            (g == 0)
            & (gap >= 0.43)
            & (ndimage.distance_transform_edt(g == 0) * CELL >= 0.23)
        )
        rows, cols = np.nonzero(free)
        if not len(rows):
            return False
        xy = metric(np.c_[cols, rows])
        start = np.linalg.norm(xy - self.map.pose[:2], axis=1)
        if start.min() > 0.27:
            return False
        index = np.full(g.shape, -1, int)
        index[rows, cols] = np.arange(len(rows))
        src = []
        dst = []
        weights = []
        for a, b in [(1, 0), (0, 1), (1, 1), (1, -1)]:
            ok = free[rows + a, cols + b] & free[rows + a, cols] & free[rows, cols + b]
            i = index[rows[ok], cols[ok]]
            j = index[rows[ok] + a, cols[ok] + b]
            src.extend([i, j])
            dst.extend([j, i])
            w = (
                math.hypot(a, b)
                * CELL
                * (1 + np.maximum(0, 0.68 - gap[rows[ok], cols[ok]]) * 6)
            )
            weights.extend([w, w])
        graph = csr_matrix(
            (np.concatenate(weights), (np.concatenate(src), np.concatenate(dst))),
            shape=(len(xy), len(xy)),
        )
        self.cost, self.pred = dijkstra(
            graph, indices=int(start.argmin()), return_predecessors=True
        )
        self.xy = xy
        self.free = free
        return True

    def gain(self, position):
        # Discount apparent gaps behind obstacles (e.g. the back of a bookcase).
        # Count distinct unknown cells visible from this standoff up to the first return.
        offsets = XY[::2, None, :] * np.arange(0.08, RANGE, 0.05)[None, :, None]
        x, y = cell(position + offsets).transpose(2, 0, 1)
        g = self.map.grid[y.clip(0, SIDE - 1), x.clip(0, SIDE - 1)]
        block = ndimage.binary_dilation(self.map.grid == 100)
        visible = ~np.maximum.accumulate(
            block[y.clip(0, SIDE - 1), x.clip(0, SIDE - 1)], axis=1
        )
        unknown = (g < 0) & visible
        return len(np.unique((y * SIDE + x)[unknown])) * CELL**2

    def select(self):
        frontiers = self.frontiers()
        best = -math.inf
        self.candidates = []
        for f in frontiers:
            d = np.linalg.norm(self.xy - f, axis=1)
            d[~np.isfinite(self.cost)] = np.inf
            i = d.argmin()
            q = self.xy[i]
            if (
                d[i] > 0.98
                or self.cost[i] < 0.52
                or any(math.dist(q, v) < 0.6 for v in self.visited + self.avoided)
            ):
                continue
            gain = self.gain(q)
            if gain < 2.5:
                continue
            self.candidates.append(q.tolist())
            score = gain / (1 + 0.25 * self.cost[i])
            if score > best:
                best = score
                self.goal = q.copy()
        if self.goal is None:
            self.returning = True
            self.goal = self.origin.copy()

    def route(self):
        delta = np.linalg.norm(self.xy - self.goal, axis=1)
        delta[~np.isfinite(self.cost)] = np.inf
        i = delta.argmin()
        if delta[i] > (0.19 if self.returning else 0.38):
            return []
        points = []
        while i >= 0:
            points.append(self.xy[i])
            i = self.pred[i]
        points.reverse()
        if self.returning:
            goal_x, goal_y = cell(self.goal)
            if not self.free[goal_y, goal_x]:
                if self.target_yaw is None or delta.min() > 0.10:
                    return []
            else:
                points[-1] = self.goal
        elif delta.min() > 0.18:
            self.goal = points[-1].copy()
        start = self.map.pose[:2]
        result = []
        while points:
            j = len(points) - 1
            while j > 0:
                x, y = cell(
                    np.linspace(
                        start,
                        points[j],
                        max(3, math.ceil(math.dist(start, points[j]) / 0.03)),
                    )
                ).T
                if self.free[y, x].all():
                    break
                j -= 1
            result.append(points[j].tolist())
            start = points[j]
            points = points[j + 1 :]
        return result

    def step(self, scan):
        m = self.map
        if not m.integrate(scan):
            self.rejected += 1
            if self.rejected >= 5:
                self.failure = "雷达定位丢失"
            self.path = []
            return
        self.rejected = 0
        xy = m.pose[:2]
        if self.target_yaw is None and (
            not m.poses
            or math.dist(m.poses[-1][:2], xy) > 0.33
            or abs(m.poses[-1][2] - m.pose[2]) > 0.42
        ):
            m.poses.append(m.pose.copy())
            m.ranges.append(scan.copy())
        if (
            self.goal is not None
            and not self.returning
            and math.dist(xy, self.goal) < 0.25
        ):
            self.visited.append(self.goal.tolist())
            self.goal = None
            self.path = []
        if self.goal is None or not self.path or m.count % 5 == 0:
            if not self.graph():
                self.path = []
            else:
                if self.goal is None:
                    self.select()
                self.path = self.route()
            if not self.path:
                self.blocked += 1
                if self.blocked >= 12:
                    if self.goal is not None and not self.returning:
                        self.avoided.append(self.goal.tolist())
                        self.goal = None
                        self.blocked = 0
                    else:
                        self.failure = "雷达地图没有可通行的返程路线"
                return
            self.blocked = 0
        while len(self.path) > 1 and math.dist(xy, self.path[0]) < 0.2:
            self.path.pop(0)


def snapshot(s):
    import base64
    import zlib

    m = s.map
    return {
        "views": len(m.poses),
        "target_yaw": s.target_yaw,
        "pose": m.pose.round(5).tolist(),
        "path": s.path,
        "goal": None if s.goal is None else s.goal.tolist(),
        "candidates": s.candidates,
        "goals": len(s.visited),
        "skipped": len(s.avoided),
        "returning": s.returning,
        "error": s.failure,
        "area": round(float(np.count_nonzero(m.grid >= 0)) * CELL**2, 2),
        "scans": m.count,
        "points": len(m.cloud),
        "residual": round(m.residual, 4),
        "inliers": m.inliers,
        "side": SIDE,
        "cell": CELL,
        "trail": np.array(m.trail).round(2).tolist(),
        "grid": base64.b64encode(zlib.compress(m.grid.tobytes(), 1)).decode("ascii"),
    }


def save(m):
    import time

    out = MAPS / str(time.time_ns())
    out.mkdir(parents=True, mode=0o700)
    cloud = np.asarray(list(m.cloud.values()), dtype="<f4").reshape(-1, 3)
    np.savez_compressed(
        out / "survey.npz",
        version=FORMAT,
        samples=m.samples,
        poses=m.poses,
        ranges=m.ranges,
        grid=m.grid,
        pose=m.pose,
        cell=CELL,
        origin=[-MID * CELL] * 2,
        trail=m.trail,
    )
    with (out / "cloud.ply").open("wb") as f:
        f.write(
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n".encode()
        )
        f.write(cloud.tobytes())
    from radar_restore import build_premap

    build_premap(out, m.poses, m.ranges)
    return str(out)


def serve():
    import json
    import socket
    import sys

    from radar_scan import UNITS

    s = Survey()
    job = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    mode = job.get("mode", "explore")
    matcher = None
    aligned = False
    with socket.socket(fileno=int(sys.argv[1])) as sock, sock.makefile("rb") as stream:
        while op := stream.read(1):
            if op == b"S":
                raw = stream.read(len(UNITS) * 4)
                if len(raw) != len(UNITS) * 4:
                    break
                scan = np.frombuffer(raw, "<f4")
                if job and not aligned:
                    from radar_restore import Relocalizer

                    try:
                        if matcher is None:
                            folder = archive(job["map"])
                            matcher = Relocalizer(s.map, folder)
                        if not matcher.verify(s.map, scan):
                            sock.sendall(b'{"aligning":true}\n')
                            continue
                        aligned = True
                        s.origin = s.map.pose[:2].copy()
                        if mode == "view":
                            i = job["index"]
                            if (
                                not 0 <= i < len(s.map.poses)
                                or not photo(folder, i).is_file()
                            ):
                                raise ValueError("拍摄点已失效")
                            target = s.map.poses[i]
                            s.returning = True
                            s.goal = target[:2].copy()
                            s.target_yaw = float(target[2])
                    except Exception as exc:  # noqa: BLE001 - report backend failures across the process boundary
                        sock.sendall(
                            json.dumps(
                                {"failure": "重定位失败 · " + str(exc)[:100]}
                            ).encode()
                            + b"\n"
                        )
                        return
                if mode != "locate":
                    s.step(scan)
                data = snapshot(s)
                if matcher:
                    data["match"] = round(matcher.score, 3)
                    data["mode"] = mode
            elif op == b"F":
                try:
                    data = {"saved": save(s.map)}
                except Exception as exc:  # noqa: BLE001 - report backend failures across the process boundary
                    data = {"failure": "保存地图失败 · " + str(exc)[:100]}
            else:
                break
            sock.sendall(
                json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
                + b"\n"
            )
            if op == b"F":
                break


if __name__ == "__main__":
    serve()
