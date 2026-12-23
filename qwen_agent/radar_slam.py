"""Planar scan-to-submap SLAM, obstacle projection and a 3D voxel cloud. Range-only input."""

import math

import numpy as np
from radar_scan import HEIGHTS, RANGE, UNITS, XY, Z0, N
from scipy.spatial import cKDTree

CELL = 0.08
SIDE = 288
MID = SIDE // 2
RAYS = np.arange(0.01, RANGE, 0.04)


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s], [-s, c]])


def cell(xy):
    return np.floor(np.asarray(xy) / CELL + MID).astype(int)


def metric(ij):
    return (np.asarray(ij) + 0.5 - MID) * CELL


class ScanMap:
    def __init__(self):
        self.poses = []
        self.ranges = []
        self.pose = np.zeros(3)
        self.grid = np.full((SIDE, SIDE), -1, np.int8)
        self.clear = np.zeros_like(self.grid, np.uint8)
        self.samples = np.empty((0, 4))
        self.cloud = {}
        self.tree = None
        self.trail = []
        self.count = 0
        self.residual = 0.0
        self.inliers = 0

    def register(self, scan):
        # Only the upper ring is used for registration, avoiding feet and moving parcels.
        dist = scan[(len(HEIGHTS) - 1) * N : len(HEIGHTS) * N]
        p = XY * np.where(np.isfinite(dist), dist, 0)[:, None]
        prev = np.roll(p, 1, axis=0)
        after = np.roll(p, -1, axis=0)
        tangent = after - prev
        length = np.linalg.norm(tangent, axis=1)
        good = (
            (length > 0.01)
            & (length < 0.42)
            & (np.linalg.norm(2 * p - prev - after, axis=1) < 0.025)
            & (dist > 0.16)
            & np.isfinite(dist)
        )
        normals = tangent[good, ::-1] * [-1, 1] / length[good, None]
        p = p[good]
        if len(p) < 35:
            return False
        pose = self.pose.copy()
        if self.tree is not None:
            for i in range(12):
                rot = rotation(pose[2])
                ray = p @ rot
                points = ray + pose[:2]
                distance, index = self.tree.query(points)
                nb = self.samples[index]
                keep = (distance < (0.31 if i < 4 else 0.16)) & (
                    np.abs(((normals @ rot) * nb[:, 2:]).sum(1)) > 0.91
                )
                if keep.sum() < max(30, len(p) * 0.44):
                    return False
                n = nb[keep, 2:]
                e = ((nb[keep, :2] - points[keep]) * n).sum(1)
                jac = np.c_[n, ray[keep, 0] * n[:, 1] - ray[keep, 1] * n[:, 0]]
                weight = np.minimum(
                    1.0, (0.06 if i < 3 else 0.012) / np.maximum(np.abs(e), 1e-6)
                )
                delta, _, rank, _ = np.linalg.lstsq(
                    jac * weight[:, None], e * weight, rcond=0.001
                )
                if rank < 3:
                    return False
                pose += delta
                if np.linalg.norm(delta) < 0.0001:
                    break
            self.residual = float(np.median(np.abs(e)))
            self.inliers = int(keep.sum())
            if (
                self.residual > 0.04
                or np.linalg.norm(pose[:2] - self.pose[:2]) > 0.28
                or abs(pose[2] - self.pose[2]) > 0.26
            ):
                return False
        self.pose = pose
        if self.tree is None or self.count % 3 == 0:
            r = rotation(pose[2])
            pts = p @ r + pose[:2]
            fresh = (
                np.ones(len(pts), bool)
                if self.tree is None
                else self.tree.query(pts)[0] > 0.029
            )
            if fresh.any():
                self.samples = np.vstack(
                    [self.samples, np.c_[pts[fresh], normals[fresh] @ r]]
                )
                self.tree = cKDTree(self.samples[:, :2])
        return True

    def integrate(self, scan):
        if not self.register(scan):
            return False
        pose = self.pose
        xy = pose[:2]
        rot = rotation(pose[2])
        if np.max(abs(xy)) > MID * CELL - RANGE - 0.12:
            return False
        vec = XY @ rot
        # Nearest return across horizontal planes is the collision envelope.
        hit = scan[: len(HEIGHTS) * N].reshape(-1, N).min(axis=0)
        beam, t = np.where(RAYS[None, :] < hit[:, None] - 0.025)
        x, y = cell(xy + vec[beam] * RAYS[t, None]).T
        self.clear[y, x] = np.minimum(self.clear[y, x] + 1, 8)
        vacant = (self.grid[y, x] != 100) | (self.clear[y, x] >= 4)
        self.grid[y[vacant], x[vacant]] = 0
        close = hit <= RANGE
        x, y = cell(xy + vec[close] * hit[close, None]).T
        self.grid[y, x] = 100
        self.clear[y, x] = 0
        if self.count % 3 == 0:
            mask = scan <= RANGE
            xyz = UNITS[mask] * scan[mask, None]
            xyz[:, 2] += Z0[mask]
            xyz[:, :2] = xyz[:, :2] @ rot + xy
            vox = np.floor(xyz / 0.06).astype("<i2")
            self.cloud.update(
                zip(vox.view("V6").ravel().tolist(), xyz.astype("<f4").tolist())
            )
        if not self.trail or math.dist(xy, self.trail[-1]) > 0.08:
            self.trail.append(xy.tolist())
        self.count += 1
        return True
