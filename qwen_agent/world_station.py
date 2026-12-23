"""Shared map coordinates and docking control. This module does not import MuJoCo."""

import math

import numpy as np

X = -1.5
FOLD_Y = -0.72
DOCK = np.array([X + 0.365, 0.0])
TABLE = 0.775
HEIGHT = TABLE + 0.084
SPAN = 0.112


def park(plan, xy, yaw, speed, spin, dock=DOCK):
    # Approach from the open side and refine alignment before reaching out.
    delta = dock - xy
    distance = float(np.linalg.norm(delta))
    plan.distance = distance
    plan.target = dock
    a = math.pi - yaw
    error = math.atan2(math.sin(a), math.cos(a))
    c, s = math.cos(yaw), math.sin(yaw)
    forward, side = np.array([[c, s], [-s, c]]) @ delta
    goal = np.zeros(3)
    if abs(error) > 0.067:
        goal[2] = np.sign(error) * np.clip(abs(error) * 1.6, 0.145, 0.58)
    if abs(error) < 0.42:
        if abs(forward) > 0.029:
            goal[0] = np.sign(forward) * np.clip(abs(forward) * 1.6, 0.105, 0.32)
        if abs(side) > 0.029:
            goal[1] = np.sign(side) * np.clip(abs(side) * 1.6, 0.105, 0.2)
    plan.cmd += np.clip(goal - plan.cmd, -0.042, 0.042)
    aligned = (
        abs(delta[0]) < 0.039
        and abs(delta[1]) < 0.039
        and abs(error) < 0.084
        and speed < 0.16
        and abs(spin) < 0.3
        and np.linalg.norm(plan.cmd) < 0.02
    )
    plan.dwell = plan.dwell + 0.02 if aligned else 0
    if plan.dwell > 0.3:
        return plan.advance("已对准工作台")
    return plan.cmd.copy()
