"""Orbit view for surveys saved by the private LiDAR worker."""

import json
import math
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QDialog
from semantic_view import draw_labels


class Cloud(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle("小千 · 激光雷达点云")
        self.resize(1040, 735)
        self.setMinimumSize(640, 480)
        self.setCursor(Qt.OpenHandCursor)
        directory = Path(path)
        labels = directory / "semantics.json"
        self.labels = (
            json.loads(labels.read_text())["labels"] if labels.exists() else {}
        )
        raw = (directory / "cloud.ply").read_bytes()
        header, body = raw.split(b"end_header\n", 1)
        self.xyz = np.frombuffer(body, "<f4").reshape(-1, 3)
        if f"element vertex {len(self.xyz)}\n".encode() not in header or not len(
            self.xyz
        ):
            raise ValueError("点云长度不一致")
        with np.load(directory / "survey.npz") as m:
            self.trail = np.c_[m["trail"], np.full(len(m["trail"]), 0.08)]
        lo, hi = self.xyz.min(0), self.xyz.max(0)
        self.center = 0.5 * (lo + hi)
        self.span = max(1.0, np.linalg.norm(hi - lo))
        levels = [0, 0.1, 0.36, 0.78, 1.25, 1.85, 2.35]
        palette = np.array(
            [
                [34, 57, 78],
                [48, 96, 140],
                [67, 178, 238],
                [62, 227, 208],
                [143, 244, 192],
                [255, 196, 109],
                [254, 136, 95],
            ]
        )
        self.rgb = np.column_stack(
            [np.interp(self.xyz[:, 2], levels, row) for row in palette.T]
        ).astype(np.uint8)
        self.anchor = None
        self.reset()

    def reset(self):
        self.yaw = 0.32
        self.tilt = 0.92
        self.zoom = 0.76
        self.path = True
        self.tags = True
        self.update()

    def mousePressEvent(self, e):
        self.anchor = e.pos()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.anchor is None:
            return
        d = e.pos() - self.anchor
        self.anchor = e.pos()
        self.yaw += d.x() * 0.008
        self.tilt = np.clip(self.tilt - d.y() * 0.008, -1.55, 1.57)
        self.update()

    def mouseReleaseEvent(self, e):
        self.anchor = None
        self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self, e):
        self.zoom = np.clip(self.zoom * 1.12 ** (e.angleDelta().y() / 120), 0.36, 5.0)
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_L:
            self.tags = not self.tags
            self.update()
        elif e.key() == Qt.Key_R:
            self.reset()
        elif e.key() == Qt.Key_T:
            self.path = not self.path
            self.update()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, event):
        w, h = self.width(), self.height()
        p = QPainter(self)
        a, b = math.cos(self.yaw), math.sin(self.yaw)
        c, d = math.cos(self.tilt), math.sin(self.tilt)
        axes = np.array(
            [[a, -b, 0], [-b * d, -a * d, -c], [-b * c, -a * c, d]], np.float32
        )
        scale = self.zoom * min(w, h * 1.5) / self.span

        def project(points):
            return ((points - self.center) @ axes.T) * scale + np.array(
                [w / 2, h / 2, 0]
            )

        xy = project(self.xyz)
        i = np.argsort(xy[:, 2])
        x, y = xy[i, :2].astype(int).T
        valid = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
        x, y, colors = x[valid], y[valid], self.rgb[i[valid]]
        image = np.empty((h, w, 3), np.uint8)
        image[:] = [11, 24, 41]
        for dx, dy in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
            image[y + dy, x + dx] = colors * 0.72
        image[y, x] = colors
        p.drawImage(0, 0, QImage(image.data, w, h, w * 3, QImage.Format_RGB888))
        p.setRenderHint(QPainter.Antialiasing)
        if self.path:
            line = QPainterPath()
            for k, (x, y, _) in enumerate(project(self.trail)):
                (line.lineTo if k else line.moveTo)(x, y)
            p.setPen(QPen(QColor("#ffc25a"), 2.1))
            p.drawPath(line)
            p.setBrush(QColor("#ffc25a"))
            p.drawEllipse(QPointF(*project(self.trail[:1])[0, :2]), 5.0, 5.0)
        if self.labels and self.tags:
            draw_labels(p, w, h, self.labels, lambda xyz: project(np.asarray(xyz))[:2])
        p.setPen(QColor("#9affa8"))
        p.setFont(QFont("Noto Sans CJK SC", 13, QFont.Medium))
        p.drawText(24, 37, "G1   /   三维激光点云")
        p.setPen(QColor("#d4e7ff"))
        p.setFont(QFont("Noto Sans CJK SC", 10))
        p.drawText(
            24,
            61,
            f"{len(self.xyz):,} 个点    ·    按高度着色"
            + (f"    ·    {len(self.labels)} 个标签" if self.labels else ""),
        )
        p.drawText(
            24,
            h - 22,
            "拖动旋转      滚轮缩放      L  语义标签      T  开关轨迹      R  复位      Esc  关闭",
        )
