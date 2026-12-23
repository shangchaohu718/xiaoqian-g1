"""Calibrated, level virtual LiDAR array. Only metric ranges cross the sensor boundary."""

import math

import numpy as np

N = 320
RANGE = 3.45
MAX = 6.5
AZ = np.arange(N) * math.tau / N
XY = np.c_[np.cos(AZ), np.sin(AZ)]
HEIGHTS = (0.24, 0.395, 0.75, 1.25)
TILT = np.deg2rad([-46, -34, -26, -19, -14, -9, 6, 13, 21, 32])
VECTORS = np.vstack(
    [np.c_[np.cos(a) * XY, np.full(N, np.sin(a))] for a in [0.0, *TILT]]
)
UNITS = np.vstack([np.tile(np.c_[XY, np.zeros(N)], (len(HEIGHTS) - 1, 1)), VECTORS])
Z0 = np.repeat([*HEIGHTS, *([HEIGHTS[-1]] * len(TILT))], N)


def measure(model, data, origin, yaw, robot):
    import mujoco as mj

    # The rangefinder is yaw-coupled and roll/pitch stabilized. Mask self only.
    c, s = math.cos(yaw), math.sin(yaw)
    beams = VECTORS @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    dist = np.empty(len(UNITS))
    geom = np.empty(len(beams), np.int32)
    groups = model.geom_group.copy()
    mask = np.ones(6, np.uint8)
    mask[4] = 0
    try:
        model.geom_group[groups == 4] = 0
        if robot is not None:
            model.geom_group[
                model.body_rootid[model.geom_bodyid] == model.body_rootid[robot]
            ] = 4
        for i, z in enumerate(HEIGHTS):
            n = len(beams) if i == len(HEIGHTS) - 1 else N
            mj.mj_multiRay(
                model,
                data,
                np.array([*origin, z]),
                beams[:n].ravel(),
                mask,
                True,
                -1,
                geom[:n],
                dist[i * N : i * N + n],
                None,
                n,
                MAX,
            )
    finally:
        model.geom_group[:] = groups
    dist[(dist <= 0) | (dist > MAX)] = np.inf
    return dist.astype("<f4")
