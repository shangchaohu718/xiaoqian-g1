"""Head mounted RGB-D view. Object estimates use the rendered pixels, never body ids."""

import math

import mujoco as mj
import numpy as np
from world_frames import EH, EW


def add_eye(spec):
    a = math.radians(36)
    c, s = math.cos(a), math.sin(a)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, np.array([0, s, -c, -1, 0, 0, 0, c, s]))
    spec.body("pelvis").add_camera(
        name="g1_eyes", pos=[0.093, 0, 0.43], quat=quat, fovy=82
    )


def colors(frame):
    red, green, blue = frame.transpose(2, 0, 1)
    return {
        "红箱": (red > 90) & (green < red * 0.52) & (blue < red * 0.55),
        "蓝箱": (blue > 95) & (red < blue * 0.32) & (green < blue * 0.72),
        "绿球": (green > 100) & (red < green * 0.35) & (blue < green * 0.48),
        "粉箱": (red > 95) & (blue > red * 0.58) & (green < red * 0.42),
    }


class Eye:
    def __init__(self, b):
        self.renderer = mj.Renderer(b.model, height=EH, width=EW)
        self.b = b
        self.home = b.home
        self.options = mj.MjvOption()
        if b.home:
            self.options.geomgroup[5] = 1
        self.image = np.zeros((EH, EW, 3), np.uint8)
        self.visible = {}
        self.regions = {}
        self.frame_time = -1

    def read(self, d):
        r = self.renderer
        r.update_scene(d, camera="g1_eyes", scene_option=self.options)
        for flag in (mj.mjtRndFlag.mjRND_REFLECTION, mj.mjtRndFlag.mjRND_SHADOW):
            r.scene.flags[flag] = False
        self.image = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        a, c = r.scene.camera
        eye = (a.pos + c.pos) * 0.5
        f = a.forward
        up = a.up
        right = np.cross(f, up)
        scale = (a.frustum_top - a.frustum_bottom) / a.frustum_near / EH
        self.optics = (eye.copy(), f.copy(), right.copy(), up.copy(), scale, depth)
        self.frame_time = d.time
        self.visible = {}
        self.regions = {}
        for key, mask in colors(self.image).items():
            ys, xs = np.nonzero(mask)
            if len(xs) < 20:
                continue
            self.regions[key] = [
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max()),
            ]
            points = eye + depth[ys, xs, None] * (
                f
                + scale
                * (
                    (xs + 0.5 - EW / 2)[:, None] * right
                    + (EH / 2 - 0.5 - ys)[:, None] * up
                )
            )
            if self.home and key != "粉箱":
                # Edge pixels can mix a foreground wall with a distant object.
                center = np.median(points, axis=0)
                points = points[np.linalg.norm(points - center, axis=1) < 0.58]
                if len(points) < 18:
                    continue
            # A horizontal top face gives a metric centre even when side faces dominate.
            top = points[points[:, 2] > np.percentile(points[:, 2], 98) - 0.012]
            if len(top) < 10 or xs.min() == 0 or xs.max() == EW - 1:
                continue
            center = 0.5 * (top.min(0) + top.max(0))
            if not np.isfinite(center).all():
                continue
            self.visible[key] = center
        return self.visible

    def cleared(self, xy):
        """Verify free space behind a remembered location using current depth."""
        if self.frame_time < 0:
            return False
        eye, f, right, up, scale, depth = self.optics
        ray = np.array([*xy, 0.25]) - eye
        z = ray @ f
        if not 0.65 < z < 3.8:
            return False
        x, y = (
            int(EW / 2 + ray @ right / (scale * z)),
            int(EH / 2 - ray @ up / (scale * z)),
        )
        if not (24 < x < EW - 24 and 20 < y < EH - 20):
            return False
        patch = depth[y - 4 : y + 5, x - 4 : x + 5]
        return np.count_nonzero(patch > z + 0.085) > 0.85 * patch.size
