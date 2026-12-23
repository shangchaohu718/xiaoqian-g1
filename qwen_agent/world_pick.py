"""Static workbench with a movable prop."""

import mujoco as mj
from world_station import HEIGHT, SPAN, TABLE, X


def add_bench(spec):
    world = spec.worldbody

    def geom(name, x, y, z, w, l, h, rgba, **kw):
        return world.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[w, l, h],
            pos=[x, y, z],
            rgba=rgba,
            **kw,
        )

    geom("bench", X, 0, TABLE - 0.025, 0.15, 0.41, 0.025, [0.37, 0.42, 0.49, 1])
    for s in (-1, 1):
        geom(
            "leg" + str(s),
            X,
            s * 0.33,
            TABLE / 2 - 0.025,
            0.096,
            0.035,
            TABLE / 2 - 0.025,
            [0.22, 0.3, 0.36, 1],
        )
        geom(
            "pad" + str(s),
            X,
            s * SPAN,
            TABLE + 0.001,
            0.123,
            0.102,
            0.001,
            [0.26, 0.8, 0.57, 1] if s > 0 else [0.72, 0.68, 0.45, 1],
            contype=0,
            conaffinity=0,
        )
    obj = world.add_body(name="parcel", pos=[X, -SPAN, HEIGHT + 0.001])
    obj.add_freejoint()
    for z, w, l, h, m in [
        (0, 0.085, 0.078, 0.084, 0.19),
        (0.076, 0.09, 0.101, 0.009, 0.035),
    ]:
        obj.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[w, l, h],
            pos=[0, 0, z],
            mass=m,
            rgba=[0.98, 0.17, 0.77, 1],
            friction=[2.0, 0.01, 0.001],
            condim=4,
        )
