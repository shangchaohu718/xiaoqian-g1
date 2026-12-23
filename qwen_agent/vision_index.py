"""Offline DimOS SpatialMemory worker, one isolated Chroma collection per survey."""

import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from map_archive import archive, photo

TERMS = {
    "沙发": "a teal sofa with cushions in a living room",
    "茶几": "a wooden coffee table in front of a couch",
    "椅子": "a blue chair in front of a desk",
    "书桌": "a wooden desk with a computer monitor and chair",
    "电脑": "a computer monitor on a desk",
    "书架": "a wooden bookshelf full of colorful books",
    "书柜": "a bookshelf with books",
    "货架": "a storage shelf stacked with cardboard boxes",
    "绿球": "a bright green ball on the floor",
    "红箱": "a bright red cube on the floor",
    "蓝箱": "a bright blue cube on the floor",
    "粉箱": "a small pink box on a workbench",
    "电视": "a TV screen on the wall",
    "盆栽": "a green potted plant",
    "工作台": "a workbench with a small pink box",
    "客厅": "a living room with a couch",
    "书房": "a study with a desk and bookcase",
    "储物间": "a storeroom with shelving",
}


def send(**kwargs):
    print(
        "@vision " + json.dumps(kwargs, ensure_ascii=False, allow_nan=False), flush=True
    )


class Index:
    def __init__(self, path):
        from dimos.perception.experimental.spatial_perception import SpatialMemory
        from dimos.perception.experimental.visual_memory import VisualMemory

        cache = (
            Path(os.environ["XDG_CACHE_HOME"])
            / "dimos/data/102f11bb0aa952b3cebc4491c5ed3f21/models_clip"
        )
        if not (cache / "model.onnx").is_file():
            raise FileNotFoundError("未找到 CLIP，请运行 ./install.sh")
        self.folder = path
        self.store = SpatialMemory(
            new_memory=False,
            db_path=str(path / "chroma"),
            visual_memory_path=None,
            visual_memory=VisualMemory(),
            output_dir=str(path),
        )
        self.db = self.store.vector_db
        self.collection = self.db.image_collection
        self.clip = self.store.embedding_provider
        self.cache = {}

    def build(self):
        import cv2

        with np.load(self.folder / "survey.npz", allow_pickle=False) as data:
            poses = data["poses"]
        existing = set(self.collection.get(include=[])["ids"])
        for i, (x, y, a) in enumerate(poses):
            if str(i) in existing:
                continue
            pic = cv2.imread(str(photo(self.folder, i)))
            if pic is None:
                raise ValueError("相机关键帧缺失")
            self.db.add_image_vector(
                str(i),
                pic,
                self.clip.get_embedding(pic),
                {
                    "pos_x": float(x),
                    "pos_y": float(y),
                    "rot_z": float(a),
                    "frame_id": str(i),
                },
            )
            if i % 10 == 0:
                send(progress=f"CLIP 建库 {i + 1}/{len(poses)}")
        self.count = self.collection.count()
        if self.count != len(poses) or self.count == 0:
            raise ValueError("图像向量库与地图不一致")

    def embed(self, text):
        if text not in self.cache:
            self.cache[text] = self.clip.get_text_embedding(text)
        return self.cache[text]

    def search(self, q):
        term = TERMS.get(q, q)
        prompts = [term, "a low poly 3D rendering of " + term]
        vector = np.mean([self.embed(t) for t in prompts], axis=0)
        ids = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(40, self.count),
            include=[],
        )["ids"][0]
        data = self.collection.get(ids=ids, include=["embeddings", "metadatas"])
        matrix = np.asarray(data["embeddings"])
        score = matrix @ vector
        background = np.stack(
            [
                self.embed(t)
                for t in (
                    "a blank wall",
                    "an empty floor",
                    "an empty doorway",
                    "a close up of a robot arm",
                )
            ]
        )
        rank = score - 0.55 * (matrix @ background.T).max(1)
        result = []
        for i in np.argsort(-rank):
            meta = data["metadatas"][i]
            pose = [meta["pos_x"], meta["pos_y"], meta["rot_z"]]
            if any(
                math.dist(pose[:2], prev["pose"][:2]) < 0.48
                and abs(math.remainder(pose[2] - prev["pose"][2], math.tau)) < 0.95
                for prev in result
            ):
                continue
            result.append(
                {"index": int(data["ids"][i]), "pose": pose, "score": float(score[i])}
            )
            if len(result) == 4:
                break
        return result


def main():
    index = None
    for line in sys.stdin:
        try:
            req = json.loads(line)
            path = archive(req["map"])
            if not index or index.folder != path:
                send(progress="正在载入本机 DimOS / CLIP")
                index = None
                new = Index(path)
                new.build()
                index = new
            query = req.get("query", "").strip()[:80]
            send(
                folder=path.name,
                query=query,
                count=index.count,
                results=index.search(query) if query else [],
            )
        except Exception as exc:  # noqa: BLE001 - report backend failures across the process boundary
            traceback.print_exc(file=sys.stderr)
            send(error=str(exc)[:160])


if __name__ == "__main__":
    main()
