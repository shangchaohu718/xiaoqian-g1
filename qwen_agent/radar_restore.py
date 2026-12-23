"""Global 2D range matching and independent DimOS 3D wall verification."""

import math

import numpy as np
from map_archive import FORMAT
from radar_scan import HEIGHTS, RANGE, UNITS, XY, Z0, N
from radar_slam import CELL, SIDE, cell, metric, rotation
from scipy import ndimage
from scipy.spatial import cKDTree


def cloud(scan, pose=None):
    mask = (scan <= RANGE) & (scan > 0.1)
    pts = UNITS[mask] * scan[mask, None]
    pts[:, 2] += Z0[mask]
    if pose is not None:
        pts[:, :2] = pts[:, :2] @ rotation(pose[2]) + pose[:2]
    return pts.astype(np.float32)


def build_premap(folder, poses, ranges):
    from dimos.msgs.geometry_msgs.Pose import Pose
    from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2
    from dimos.navigation.go2.loop_closure.pgo_map import LIVE_PGO, PGOMap

    mapper = PGOMap(
        frame_id="map",
        voxel_size=0.05,
        pgo=LIVE_PGO.model_copy(
            update={
                "loop_closure": False,
                "key_pose_delta_trans": 0.30,
                "key_pose_delta_deg": 22.0,
            }
        ),
    )
    for i, (pos, scan) in enumerate(zip(poses, ranges, strict=True)):
        x, y, a = pos
        pose = Pose(
            float(x), float(y), 1.25, 0.0, 0.0, math.sin(a / 2), math.cos(a / 2)
        )
        mapper.add(
            PointCloud2.from_numpy(
                cloud(scan, pos), timestamp=1.0 + i * 0.5, frame_id="map"
            ),
            pose,
        )
    build = mapper.save_snapshot()
    if not build:
        raise ValueError("未取得 DimOS 关键帧")
    tmp = folder / "pending.map.db"
    build().save(tmp)
    tmp.replace(folder / "room.map.db")


def load_map(m, folder):
    with np.load(folder / "survey.npz", allow_pickle=False) as data:
        if (
            str(data["version"]) != FORMAT
            or data["cell"] != CELL
            or data["grid"].shape != (SIDE, SIDE)
        ):
            raise ValueError("地图格式不匹配")
        m.grid[:] = data["grid"]
        m.samples = data["samples"]
        m.poses = list(data["poses"])
        m.ranges = list(data["ranges"])
        m.trail = data["trail"].tolist()
    if (
        len(m.samples) < 35
        or not m.poses
        or len(m.poses) != len(m.ranges)
        or not np.isfinite(m.poses).all()
    ):
        raise ValueError("关键帧不完整")
    m.tree = cKDTree(m.samples[:, :2])
    m.count = 1
    raw = (folder / "cloud.ply").read_bytes().split(b"end_header\n", 1)[1]
    pts = np.frombuffer(raw, "<f4").reshape(-1, 3)
    vox = np.floor(pts / 0.06).astype("<i2")
    m.cloud.update(zip(vox.view("V6").ravel().tolist(), pts.tolist()))


def ring(scan):
    d = scan[(len(HEIGHTS) - 1) * N : len(HEIGHTS) * N]
    valid = np.isfinite(d) & (d > 0.16)
    return XY[valid] * d[valid, None]


def seed_pose(m, scan):
    """Correlative search over the observed floor; no world-frame spawn assumption."""
    rays = ring(scan)
    if len(rays) < 60:
        raise ValueError("有效回波不足，无法重定位")
    xy = cell(m.samples[:, :2])
    walls = np.zeros_like(m.grid, bool)
    xy = xy[(xy >= 0).all(1) & (xy < SIDE).all(1)]
    walls[xy[:, 1], xy[:, 0]] = True
    field = np.minimum(ndimage.distance_transform_edt(~walls), 4).astype(np.float32)
    free = (m.grid == 0) & (
        ndimage.distance_transform_edt(m.grid != 100) * CELL >= 0.28
    )
    starts = np.argwhere(free[::2, ::2])[:, ::-1] * 2
    if len(starts) < 5:
        raise ValueError("可匹配地图太小")
    shortlist = []
    sub = rays[:: max(1, len(rays) // 52)]
    for yaw in np.arange(96) * math.tau / 96:
        dx, dy = np.rint(sub @ rotation(yaw) / CELL).astype(int).T
        x = starts[:, 0, None] + dx
        y = starts[:, 1, None] + dy
        cost = field[y.clip(0, SIDE - 1), x.clip(0, SIDE - 1)].mean(1)
        for i in np.argpartition(cost, 4)[:4]:
            shortlist.append((float(cost[i]), *metric(starts[i]), yaw))
    # A tall wall alone can match several rooms. Score non-floor returns
    # across all rings against the 3D archive before resolving ties.
    volume = cKDTree(np.asarray(list(m.cloud.values())))
    points = cloud(scan)
    points = points[points[:, 2] > 0.12][::3]
    fits = []
    for _, x, y, yaw in sorted(shortlist)[:32]:
        m.pose = np.array([x, y, yaw])
        if not m.register(scan):
            continue
        dist = m.tree.query(rays @ rotation(m.pose[2]) + m.pose[:2])[0]
        upper = float(np.mean(dist < 0.085))
        if upper < 0.74:
            continue
        xyz = points.copy()
        xyz[:, :2] = points[:, :2] @ rotation(m.pose[2]) + m.pose[:2]
        near = volume.query(xyz, distance_upper_bound=0.14)[0]
        overlap = float(np.mean(near < 0.11))
        fits.append((0.35 * upper + 0.65 * overlap, m.pose.copy()))
    if not fits:
        raise ValueError("雷达与历史地图不匹配")
    fits.sort(key=lambda pair: -pair[0])
    score, best = fits[0]
    if score < 0.74:
        raise ValueError("重定位可信度不足")
    for value, other in fits[1:]:
        if value > score - 0.055 and (
            math.dist(other[:2], best[:2]) > 0.28
            or abs(math.remainder(other[2] - best[2], math.tau)) > 0.19
        ):
            raise ValueError("存在相似位置，请移到不同视角后再定位")
    m.pose = best


class Relocalizer:
    def __init__(self, m, folder):
        from dimos.navigation.go2.loop_closure.premap import Premap
        from dimos.navigation.go2.loop_closure.relocalizer import PremapMatcher

        load_map(m, folder)
        if not (folder / "room.map.db").is_file():
            build_premap(folder, m.poses, m.ranges)
        pre = Premap.load(folder / "room.map.db")
        self.matcher = PremapMatcher(
            pre.cloud(0.05), min_points=800, fitness_threshold=0.6
        )
        self.fixes = []
        self.score = 0.0

    def verify(self, m, scan):
        from dimos.msgs.geometry_msgs.Transform import Transform
        from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2

        if not self.fixes:
            seed_pose(m, scan)
        if not m.register(scan):
            raise ValueError("雷达复核失败")
        rays = ring(scan)
        agreement = np.mean(
            m.tree.query(rays @ rotation(m.pose[2]) + m.pose[:2])[0] < 0.085
        )
        if agreement < 0.74 or (self.fixes and math.dist(self.fixes[0], m.pose) > 0.13):
            raise ValueError("多次雷达定位不一致")
        matrix = np.eye(4)
        matrix[:2, :2] = rotation(m.pose[2]).T
        matrix[:2, 3] = m.pose[:2]
        sample = PointCloud2.from_numpy(cloud(scan), frame_id="map")
        transform = Transform.from_matrix(
            np.linalg.inv(matrix), frame_id="world", child_frame_id="map", ts=sample.ts
        )
        self.score = float(self.matcher.score(sample, transform))
        if not 0.60 <= self.score <= 1.0:
            raise ValueError(f"三维点云不匹配 · {self.score:.2f}")
        self.fixes.append(m.pose.copy())
        return len(self.fixes) >= 3
