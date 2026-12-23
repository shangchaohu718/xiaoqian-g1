"""MuJoCo physical furniture with cutaway walls for the overhead operator view."""

import mujoco as mj
from home_layout import DIV, FURNITURE, SIDE, WALLS
from world_station import TABLE

PROPS = {
    "红箱": (5.85, -2.3, [0.95, 0.16, 0.11, 1]),
    "蓝箱": (5.99, 0.81, [0.08, 0.39, 0.99, 1]),
    "绿球": (1.24, -2.37, [0.17, 0.9, 0.24, 1]),
}


def furnish(spec):
    world = spec.worldbody
    wood = "a97550"
    oak = "d7aa78"
    ink = "334154"
    cream = "eae1cb"

    def box(x, y, z, w, l, h, col, solid=True, group=0, kind=mj.mjtGeom.mjGEOM_BOX):
        rgba = [int(col[i : i + 2], 16) / 350 for i in (0, 2, 4)] + [1.0]
        return world.add_geom(
            type=kind,
            pos=[x, y, z],
            size=[w, l, h],
            rgba=rgba,
            group=group,
            contype=int(solid),
            conaffinity=int(solid),
        )

    box(2.5, 0, 0.00004, 17, 15, 0.00004, "2b3c4c", False)
    # The original floor is the only physical ground. Parquet, rugs and inlays are visual.
    for i in range(22):
        y = -SIDE + (i + 0.5) * 2 * SIDE / 22
        box(
            0.125,
            y,
            0.0002,
            2.52,
            0.15,
            0.0002,
            ["bf9972", "cfa97f", "c29c73", "cca579"][i % 4],
            False,
        )
    for s in [-1, 1]:
        for i in range(7):
            for j in range(5):
                shade = (["8b9c9e", "95a6a5"] if s < 0 else ["c6b8a2", "cbbca6"])[
                    (i + j) % 2
                ]
                box(
                    DIV + 0.35 + i * 0.7,
                    s * (0.335 + j * 0.67),
                    0.0002,
                    0.347,
                    0.332,
                    0.0002,
                    shade,
                    False,
                )
    for i, (x, y, w, h) in enumerate(WALLS):
        box(x, y, 0.145, w, h, 0.145, "8e9e9c")
        box(x, y, 0.303, w + 0.012, h + 0.012, 0.016, oak, False)
        box(x, y, 1.32, w, h, 1.03, "dcd4c6" if i != 7 else "bbcac6", True, 5)
    for s in (-1, 1):
        box(DIV, s * 1.55, 0.001, 0.126, 0.92, 0.001, wood, False)
        for y in [0.62, 2.48]:
            box(DIV, s * y, 0.2, 0.095, 0.06, 0.2, wood)
            box(DIV, s * y, 1.23, 0.095, 0.06, 0.83, wood, True, 5)
        box(DIV, s * 1.55, 2.1, 0.095, 0.99, 0.065, wood, True, 5)

    def rug(x, y, w, h, col):
        for delta, tint, z in [
            (0, col, 0.00065),
            (0.05, cream, 0.001),
            (0.069, col, 0.0014),
        ]:
            box(x, y, z, w - delta, h - delta, 0.00017, tint, False)

    rug(-0.46, 1.64, 1.27, 0.74, "59797d")
    rug(5.05, 2.12, 1.26, 0.91, "9c7b69")

    def legs(x, y, w, l, h):
        for a in (-1, 1):
            for b in (-1, 1):
                box(
                    x + a * (w - 0.06),
                    y + b * (l - 0.06),
                    h / 2,
                    0.034,
                    0.034,
                    h / 2,
                    ink,
                )

    x, y, w, l = FURNITURE["叠衣台"]
    legs(x, y, w, l, TABLE - 0.05)
    box(x, y, TABLE - 0.025, w, l, 0.025, "526478")
    x, y, w, l = FURNITURE["沙发"]
    box(x, y, 0.21, w, l, 0.17, "355257")
    box(x, y + 0.31, 0.53, w, 0.12, 0.31, "42676a")
    for s in [-1, 1]:
        box(x + s * 1.09, y, 0.44, 0.1, l, 0.18, "42676a")
        box(x + s * 0.49, y - 0.1, 0.42, 0.48, 0.32, 0.075, "658b87")
        box(x + s * 0.49, y + 0.145, 0.64, 0.47, 0.075, 0.16, "70968c")
        box(
            x + s * 0.76,
            y + 0.005,
            0.625,
            0.164,
            0.084,
            0.143,
            "daad64" if s == 1 else "ecd7ad",
            False,
        )
    for label, top in [("茶几", 0.43), ("书桌", 0.78), ("椅子", 0.45)]:
        x, y, w, l = FURNITURE[label]
        legs(x, y, w, l, top - 0.06)
        box(x, y, top - 0.03, w, l, 0.03, oak if label != "椅子" else "516972")
    box(4.74, 2.13, 0.69, 0.26, 0.04, 0.24, "516972")
    box(5.0, 3.03, 0.81, 0.24, 0.11, 0.025, ink)
    box(5.0, 3.03, 1.025, 0.32, 0.047, 0.195, ink)
    box(5.0, 2.98, 1.03, 0.294, 0.01, 0.165, "637f91", False)
    box(5.0, 2.74, 0.795, 0.23, 0.08, 0.014, "4a535c")
    for i, col in enumerate(["496971", "cfa46d", "e9dabe"]):
        box(-0.57, 1.65, 0.45 + 0.037 * i, 0.155, 0.1, 0.018, col, False)
    for label in ("电视柜", "矮柜"):
        x, y, w, l = FURNITURE[label]
        box(x, y, 0.245, w, l, 0.245, wood)
        box(x, y, 0.51, w + 0.015, l + 0.012, 0.025, oak)
        for i in range(3):
            box(
                x + (i - 1) * w * 2 / 3,
                y + l,
                0.269,
                w / 3 - 0.01,
                0.015,
                0.198,
                "c29b74",
                False,
            )
    box(-0.45, -3.08, 0.965, 0.69, 0.045, 0.4, ink)
    box(-0.45, -3.03, 0.975, 0.65, 0.009, 0.359, "425467", False)
    for label in ("书架", "货架"):
        x, y, w, l = FURNITURE[label]
        books = label == "书架"
        frame = wood if books else ink
        for s in (-1, 1):
            box(x, y + s * (l - 0.027), 0.81, w, 0.028, 0.81, frame)
        for i in range(5):
            box(x, y, 0.09 + 0.38 * i, w, l, 0.026, oak if books else "70858b")
            if i == 4:
                break
            if books:
                for j in range(14):
                    if (i + j) % 7 == 1:
                        continue
                    h = 0.111 + 0.014 * ((i + j) % 4)
                    box(
                        x - 0.077,
                        y - l + 0.147 + j * 0.135,
                        0.12 + 0.38 * i + h,
                        0.134,
                        0.06,
                        h,
                        ["af7258", "4c6971", "bd9c65", "eee0c6", "647f74"][
                            (i * 3 + j) % 5
                        ],
                        False,
                    )
            else:
                for j in range(3):
                    box(
                        x,
                        y + (j - 1) * 0.765,
                        0.243 + 0.38 * i,
                        0.235,
                        0.306,
                        0.127,
                        "b78d68" if j != i else "627879",
                        False,
                    )
                    box(
                        x - 0.236,
                        y + (j - 1) * 0.765,
                        0.252 + 0.38 * i,
                        0.005,
                        0.096,
                        0.04,
                        cream,
                        False,
                    )

    def plant(x, y, z, scale):
        box(
            x,
            y,
            z + scale * 0.13,
            0.15 * scale,
            0.13 * scale,
            0,
            "ba8363",
            True,
            kind=mj.mjtGeom.mjGEOM_CYLINDER,
        )
        for a, b, h in [
            (0.1, 0.07, 0.53),
            (-0.08, 0.1, 0.61),
            (0, -0.08, 0.51),
            (0, 0, 0.72),
        ]:
            box(
                x + a * scale,
                y + b * scale,
                z + h * scale,
                0.13 * scale,
                0.10 * scale,
                0.245 * scale,
                "497b5b" if b > 0 else "6e9965",
                False,
                kind=mj.mjtGeom.mjGEOM_ELLIPSOID,
            )

    plant(-2.0, -2.83, 0, 1.28)
    plant(5.84, 2.97, 0.79, 0.53)
