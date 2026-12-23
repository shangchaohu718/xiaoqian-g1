"""The apartment's fixed floor plan, in metres. No movable item positions live here."""

import heapq
import math

import numpy as np
from world_station import FOLD_Y, X

LEFT, RIGHT, SIDE, DIV = -2.4, 7.55, 3.35, 2.65
ROOMS = {"客厅": (0.65, 0.0), "书房": (4.35, 1.46), "储物间": (4.35, -1.46)}
DEST = {
    **ROOMS,
    "起点": (0.0, 0.0),
    "叠衣台": (X + 0.82, FOLD_Y),
    "沙发": (1.26, 2.12),
    "茶几": (-0.28, 0.82),
    "书桌": (5.37, 1.52),
    "书架": (6.12, 1.78),
    "货架": (5.96, -1.22),
    "绿点": (1.37, -1.32),
    "黄点": (1.37, 1.32),
}
LOOK = {
    "叠衣台": (X, FOLD_Y),
    "书桌": (5.35, 2.88),
    "沙发": (-0.42, 2.78),
    "茶几": (-0.4, 1.7),
    "书架": (7.23, 1.9),
    "货架": (7.22, -1.6),
}
ITEMS = ("红箱", "蓝箱", "绿球")
SCANS = {f"探索{k}": k for k in ROOMS}
SURVEY = "自主探索"
EXTRA = (SURVEY, *DEST, *SCANS, "绿球", "看绿球", "跟随绿球")
TOUR = [*SCANS, "起点"]
# Rectangle centre and half extents. Both simulation and planner use these.
WALLS = [
    (LEFT, 0, 0.07, SIDE + 0.07),
    (RIGHT, 0, 0.07, SIDE + 0.07),
    ((LEFT + RIGHT) / 2, SIDE, (RIGHT - LEFT) / 2, 0.07),
    ((LEFT + RIGHT) / 2, -SIDE, (RIGHT - LEFT) / 2, 0.07),
    (DIV, 0, 0.075, 0.62),
    (DIV, 2.915, 0.075, 0.435),
    (DIV, -2.915, 0.075, 0.435),
    ((DIV + RIGHT) / 2, 0, (RIGHT - DIV) / 2, 0.075),
]
FURNITURE = {
    "叠衣台": (X, FOLD_Y, 0.18, 0.28),
    "沙发": (-0.52, 2.8, 1.19, 0.44),
    "茶几": (-0.46, 1.68, 0.59, 0.29),
    "电视柜": (-0.42, -3.02, 1.12, 0.24),
    "盆栽": (-2.0, -2.83, 0.24, 0.24),
    "书桌": (5.05, 2.93, 1.05, 0.32),
    "椅子": (4.74, 2.37, 0.26, 0.27),
    "书架": (7.23, 1.94, 0.24, 1.04),
    "货架": (7.18, -1.64, 0.29, 1.23),
    "矮柜": (4.18, -3.0, 0.9, 0.25),
}
OBSTACLES = [*WALLS, *FURNITURE.values(), (-1.5, 0, 0.15, 0.41)]


def room(pos):
    return "客厅" if pos[0] < DIV else ("书房" if pos[1] > 0 else "储物间")


def free(point, margin=0.38):
    x, y = point
    return (
        LEFT < x < RIGHT
        and -SIDE < y < SIDE
        and not any(
            abs(x - a) < w + margin and abs(y - b) < h + margin
            for a, b, w, h in OBSTACLES
        )
    )


# A small grid for the static map. Inflate walls for the shoulders and feet.
STEP = 0.12
AX = np.arange(LEFT, RIGHT, STEP)
AY = np.arange(-SIDE, SIDE, STEP)
GX, GY = np.meshgrid(AX, AY, indexing="ij")
CLEAR = np.ones(GX.shape, dtype=bool)
for x, y, w, h in OBSTACLES:
    CLEAR &= (np.abs(GX - x) > w + 0.42) | (np.abs(GY - y) > h + 0.42)


def route(start, goal, items):
    start, goal = np.array(start), np.array(goal)
    grid = CLEAR.copy()
    for x, y in items:
        grid &= (GX - x) ** 2 + (GY - y) ** 2 > 0.65**2

    def snap(p):
        dist = (GX - p[0]) ** 2 + (GY - p[1]) ** 2
        i, j = np.unravel_index(np.argmin(np.where(grid, dist, np.inf)), grid.shape)
        return (int(i), int(j)), float(dist[i, j])

    a, da = snap(start)
    b, db = snap(goal)
    if da > 0.45**2 or db > 0.17**2 or not free(goal, 0.32):
        return []
    todo = [(0.0, a)]
    parent = {a: None}
    cost = {a: 0.0}
    while todo:
        _, cur = heapq.heappop(todo)
        if cur == b:
            break
        i, j = cur
        for u, v in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
        ):
            next_cell = i + u, j + v
            if not grid[next_cell] or not grid[i + u, j] or not grid[i, j + v]:
                continue
            candidate = cost[cur] + (1.414214 if u and v else 1)
            if candidate >= cost.get(next_cell, math.inf):
                continue
            cost[next_cell] = candidate
            parent[next_cell] = cur
            heapq.heappush(todo, (candidate + math.dist(next_cell, b), next_cell))
    if b not in parent:
        return []
    path = []
    curr = b
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()

    def line(i, j):
        count = 2 * max(abs(i[0] - j[0]), abs(i[1] - j[1])) + 1
        pixels = np.rint(np.linspace(i, j, count)).astype(int)
        return grid[pixels[:, 0], pixels[:, 1]].all()

    short = []
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line(path[i], path[j]):
            j -= 1
        i = j
        short.append(np.array([AX[path[i][0]], AY[path[i][1]]]))
    if short:
        short.pop()
    return [*short, goal]
