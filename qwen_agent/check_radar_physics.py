"""Run the frozen G1 and actual range-only worker, using simulator truth only to score."""

import math
from pathlib import Path

import numpy as np
from home_layout import SURVEY, room
from map_archive import MAP_JOBS, archive, photo
from radar_slam import CELL, cell
from scipy.ndimage import distance_transform_edt
from world_server import World


def run():
    world = World(home=True)
    try:
        world.render(True)
        assert not world.radar.view
        world.handle({"op": "plan", "steps": [SURVEY]})
        start = world.b.data.qpos[:2].copy()
        rooms = set()
        for i in range(14000):
            world.step()
            if i % 5 == 0:
                world.render(True)
            rooms.add(room(world.b.data.qpos))
            if i % 500 == 0:
                print(i, world.plan.status, world.radar.view.get("area"))
            if not world.plan.queue:
                break
        state = world.state()
        assert world.plan.done == [SURVEY], state["events"]
        assert rooms == {"客厅", "书房", "储物间"}
        error = float(np.linalg.norm(world.b.data.qpos[:2] - start))
        assert error < 0.25, error
        m = state["radar"]
        assert m["area"] > 48 and m["points"] > 5000
        assert m["returning"] and m["scans"] > 100
        print(state["t"], m["area"], m["points"], error, state["survey_report"])
        out = Path(m["saved"])
        assert archive(out.name) == out and (out / "room.map.db").is_file()
        with np.load(out / "survey.npz") as saved:
            assert set(np.unique(saved["grid"])) == {-1, 0, 100}
            assert np.linalg.norm(saved["pose"][:2]) < 0.2
            poses = saved["poses"]
            clearance = distance_transform_edt(saved["grid"] == 0) * CELL
            assert len(poses) == len(saved["ranges"]) > 20
            assert all(photo(out, j).is_file() for j in range(len(poses)))
        pts = (out / "cloud.ply").read_bytes().split(b"end_header\n", 1)[1]
        assert len(pts) == 12 * m["points"]
        world.handle({"op": "reset"})
        assert not world.radar.view and not world.survey_rooms
        world.handle({"op": "map_job", "mode": "view", "map": out.name, "index": -1})
        assert not world.plan.queue
        # Some views were taken while passing close to furniture. Test a
        # distant stopping point with enough room to turn in place.
        x, y = cell(poses[:, :2]).T
        distance = np.linalg.norm(poses[:, :2], axis=1)
        far = int(np.argmax(np.where(clearance[y, x] >= 0.64, distance, -1)))
        assert distance[far] > 3.5

        for mode, index in [("locate", None), ("view", far), ("view", 0)]:
            world.handle(
                {"op": "map_job", "mode": mode, "map": out.name, "index": index}
            )
            for j in range(6000):
                world.step()
                if j % 5 == 0:
                    world.render(True)
                if not world.plan.queue:
                    break
            assert world.plan.done == [MAP_JOBS[mode]], world.state()["events"]
            assert world.radar.view["match"] >= 0.60
            if index is not None:
                target = poses[index]
                error = math.dist(target[:2], world.b.data.qpos[:2])
                angle = abs(math.remainder(target[2] - world.b.yaw, math.tau))
                print("view", index, "position error", error, "yaw error", angle)
                assert error < 0.25 and angle < 0.22
    finally:
        world.radar.close()
        world.camera.close()


if __name__ == "__main__":
    run()
