"""External operator view. Only the head camera supplies object positions to tasks."""

import mujoco as mj
import numpy as np
from world_eye import Eye, colors
from world_frames import H, W


def unproject(camera, u, v, z):
    eye, right, up, forward = camera
    direction = (
        np.asarray(forward) + (u - 0.5) * np.asarray(right) + (0.5 - v) * np.asarray(up)
    )
    if direction[2] > -0.03:
        return None
    return np.array(eye) + direction * ((z - eye[2]) / direction[2])


def project(camera, xyz):
    eye, right, up, forward = map(np.array, camera)
    v = np.array(xyz) - eye
    depth = v @ forward
    if depth <= 0:
        return [-1, -1]
    return [
        0.5 + float(v @ right / (depth * (right @ right))),
        0.5 - float(v @ up / (depth * (up @ up))),
    ]


class Camera:
    def __init__(self, b):
        self.b = b
        self.eye = Eye(b)
        self.renderer = mj.Renderer(b.model, height=H, width=W)
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [0.8, 0.25, 0.24]
        self.zoom = self.cam.distance = 7.3
        self.cam.azimuth = 105
        self.cam.elevation = -41
        self.options = mj.MjvOption()
        if b.home:
            self.options.geomgroup[5] = 0
            self.cam.lookat[:] = [2.58, 0, 0.25]
            self.cam.azimuth = 90
            self.cam.elevation = -61
            self.zoom = self.cam.distance = 10.8
        self.last = {}
        self.pixels = {}

    def render(self, observe=True):
        r = self.renderer
        d = self.b.data
        center = self.cam.lookat[:2]
        offset = d.qpos[:2] - center
        center += np.sign(offset) * np.maximum(np.abs(offset) - [1.12, 1.15], 0) * 0.16
        self.cam.distance = self.zoom
        if self.b.home:
            self.cam.azimuth = 105
            ratio = np.clip((11 - self.zoom) / 5.0, 0, 1)
            self.cam.lookat[:2] = (1 - ratio) * np.array([2.58, 0]) + ratio * d.qpos[:2]
            self.cam.lookat[2] = 0.25
            self.cam.elevation = -61
        r.update_scene(
            d, camera=self.cam, scene_option=self.options if self.b.home else None
        )
        r.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        a, c = r.scene.camera
        eye = (a.pos + c.pos) * 0.5
        f = a.forward
        up = a.up
        scale = (a.frustum_top - a.frustum_bottom) / a.frustum_near
        self.matrix = [
            x.tolist() for x in (eye, np.cross(f, up) * scale * W / H, up * scale, f)
        ]
        frame = r.render()
        if observe:
            self.last = {}
            self.pixels = {}
            for name, mask in colors(frame[::3, ::3]).items():
                ys, xs = np.nonzero(mask)
                if len(xs) < 12:
                    continue
                self.pixels[name] = [
                    float((xs.min() + xs.max()) * 1.5 / W),
                    float((ys.min() + ys.max()) * 1.5 / H),
                ]
            visible = self.eye.read(d)
            self.last = {n: p[:2].tolist() for n, p in visible.items() if n != "粉箱"}
        return frame

    def close(self):
        self.eye.renderer.close()
        self.renderer.close()
