"""Unitree G1 12-DoF locomotion with a frozen public walking policy.

Observation layout and PD gains follow Unitree RL Gym's G1 deployment
configuration. See docs/UNITREE-LICENSE.md for upstream attribution.
"""

import hashlib
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from world_eye import add_eye
from world_pick import add_bench
from world_plan import MARKS

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / ".runtime/unitree"
NEUTRAL = np.tile([-0.1, 0, 0, 0.3, -0.2, 0], 2)
KP = np.tile([100, 100, 100, 150, 40, 40], 2)
KD = np.tile([2, 2, 2, 4, 2, 2], 2)


def verify_assets():
    for line in (ROOT / "scripts/unitree.sha256").read_text().splitlines():
        digest, name = line.split()
        file = ASSETS / name
        if (
            not file.is_file()
            or hashlib.sha256(file.read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError(
                f"缺少或损坏的 G1 资源 {name}，请运行 scripts/fetch_walk.py"
            )


BOXES = {
    "红箱": (2.5, -1.25, [0.95, 0.18, 0.11, 1]),
    "蓝箱": (2.5, 1.25, [0.08, 0.45, 1, 1]),
}


def build_scene(home):
    spec = mj.MjSpec.from_file(
        str(ASSETS / "resources/robots/g1_description/g1_12dof.xml")
    )
    spec.option.timestep = 0.002
    spec.stat.extent = 4.0
    spec.worldbody.add_geom(
        name="floor",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1],
        rgba=[0.38, 0.45, 0.5, 1],
    )
    spec.worldbody.add_light(
        type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[2, 0, 5],
        dir=[0.35, 0.2, -1],
        diffuse=[0.51, 0.51, 0.51],
        ambient=[0.38, 0.38, 0.38],
    )
    spec.visual.quality.shadowsize = 1024
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 600
    if home:
        from home_scene import PROPS, furnish

        furnish(spec)
    else:
        PROPS = BOXES
    for i, (name, (x, y, color)) in enumerate(PROPS.items()):
        ball = name == "绿球"
        body = spec.worldbody.add_body(name=f"prop{i}", pos=[x, y, 0.23])
        body.add_freejoint()
        if ball:
            body.joints[0].damping[0] = 0.12
        body.add_geom(
            type=mj.mjtGeom.mjGEOM_SPHERE if ball else mj.mjtGeom.mjGEOM_BOX,
            size=[0.205, 0, 0] if ball else [0.22, 0.22, 0.22],
            rgba=color,
            mass=0.55 if ball else 2.4,
        )
    for i, (x, y) in enumerate([] if home else MARKS.values()):
        color = [[0.78, 0.68, 1, 1], [0.25, 0.95, 0.65, 1], [1, 0.72, 0.14, 1]][i]
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[0.32, 0.002, 0],
            pos=[x, y, -0.001],
            rgba=color,
            contype=0,
            conaffinity=0,
        )
    add_bench(spec)
    add_eye(spec)
    model = spec.compile()
    if model.nu != 12 or not np.array_equal(model.jnt_qposadr[1:13], np.arange(7, 19)):
        raise ValueError("G1 关节布局不匹配")
    return model


class Body:
    def __init__(self, home=False):
        verify_assets()
        torch.set_num_threads(1)
        self.home = home
        self.model = build_scene(home)
        self.data = mj.MjData(self.model)
        self.pelvis = self.model.body("pelvis").id
        self.props = {
            name: self.model.body(f"prop{i}").id
            for i, name in enumerate([*BOXES, "绿球"] if home else BOXES)
        }
        self.policy = torch.jit.load(
            str(ASSETS / "deploy/pre_train/g1/motion.pt"), map_location="cpu"
        ).eval()
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.phase = "riding"
        self.action = np.zeros(12)
        self.tick = self.push_ticks = 0
        self.drag = None
        self.hold = None

    def push(self, force, angle=0):
        self.angle = angle
        self.push_ticks = 7
        self.strength = force

    @property
    def yaw(self):
        r = self.data.xmat[self.pelvis]
        return math.atan2(r[3], r[0])

    def forces(self):
        d = self.data
        d.xfrc_applied[:] = 0
        if self.push_ticks:
            a = self.yaw + self.angle
            d.xfrc_applied[self.pelvis, :2] = self.strength * np.array(
                [math.cos(a), math.sin(a)]
            )
            self.push_ticks -= 1
        if self.drag:
            box, pos = self.drag
            v = np.empty(6)
            mj.mj_objectVelocity(self.model, d, mj.mjtObj.mjOBJ_BODY, box, v, 0)
            force = 150 * (np.asarray(pos) - d.xpos[box]) - 34 * v[3:]
            force[2] += self.model.body_mass[box] * 9.81
            d.xfrc_applied[box, :3] = force.clip(-65, 65)

    @torch.inference_mode()
    def step(self, command):
        d = self.data
        self.forces()
        target = NEUTRAL + 0.25 * self.action
        for _ in range(10):
            d.ctrl[:] = (
                KP * (target - d.qpos[7:19]) - KD * d.qvel[6:18]
                if self.phase == "riding"
                else 0
            )
            mj.mj_step(self.model, d)
        self.tick += 1
        if not np.isfinite(d.qpos).all():
            raise RuntimeError("仿真状态异常")
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        if d.qpos[2] < 0.46 or rot[8] < 0.53:
            self.phase = "locked"
        if self.phase != "riding":
            return
        # The public policy keeps stepping at zero command. Compensate local drift
        # while idle, including when the mapping worker is saving a snapshot.
        if not np.any(command):
            if self.hold is None:
                self.hold = (d.qpos[:2].copy(), self.yaw)
            xy, heading = self.hold
            delta = xy - d.qpos[:2]
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            correction = 1.2 * np.array([[c, s], [-s, c]]) @ delta
            command = [
                *correction.clip(-0.18, 0.18),
                np.clip(math.remainder(heading - self.yaw, math.tau), -0.33, 0.33),
            ]
        else:
            self.hold = None
        phase = math.tau * (self.tick % 40) / 40
        obs = np.concatenate(
            (
                0.25 * d.qvel[3:6],
                -rot[6:9],
                np.asarray(command) * [2, 2, 0.25],
                d.qpos[7:19] - NEUTRAL,
                0.05 * d.qvel[6:18],
                self.action,
                [math.sin(phase), math.cos(phase)],
            )
        ).astype(np.float32)
        self.action = self.policy(torch.from_numpy(obs[None])).numpy().reshape(12)
        if not np.isfinite(self.action).all():
            raise RuntimeError("无效的步行策略输出")
