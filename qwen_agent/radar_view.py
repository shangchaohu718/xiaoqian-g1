"""Native local-grid view. Coordinates are relative to the first LiDAR sweep."""

import base64
import math
import zlib

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from semantic_view import draw_labels


def paint_map(p, rect, v, live, large=False):
    p.save()
    p.fillRect(rect, QColor("#102037"))
    w, h = rect.width(), rect.height()
    n = v["side"]
    step = v["cell"]
    grid = np.frombuffer(zlib.decompress(base64.b64decode(v["grid"])), np.int8).reshape(
        n, n
    )
    y, x = np.nonzero(grid >= 0)
    if not len(y):
        p.restore()
        return
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    a, b = (x0 + x1) / 2, (y0 + y1) / 2
    margin = 54 if large else 32
    zoom = min((w - 32) / (x1 - x0 + 4), (h - 2 * margin) / (y1 - y0 + 4))
    scale = zoom / step

    def pt(x, y):
        return QPointF(
            w / 2 + (x / step + n / 2 - a) * zoom, h / 2 - (y / step + n / 2 - b) * zoom
        )

    img = np.empty((*grid.shape, 3), np.uint8)
    img[:] = [16, 32, 55]
    img[grid == 0] = [51, 84, 108]
    img[grid == 100] = [185, 226, 245]
    img = np.ascontiguousarray(img[::-1])
    pic = QImage(img.data, n, n, 3 * n, QImage.Format_RGB888)
    p.setRenderHint(QPainter.SmoothPixmapTransform, False)
    p.drawImage(
        QRectF(w / 2 - a * zoom, h / 2 - (n - b) * zoom, n * zoom, n * zoom), pic
    )
    p.setPen(QPen(QColor(168, 206, 239, 27), 1))
    for i in range(-math.ceil(n * step / 2), math.ceil(n * step / 2)):
        p.drawLine(pt(i, -15), pt(i, 15))
        p.drawLine(pt(-15, i), pt(15, i))

    def line(points, color, style):
        if len(points) < 2:
            return
        path = QPainterPath(pt(*points[0]))
        for xy in points[1:]:
            path.lineTo(pt(*xy))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(color), 2.7 if large else 1.7, style, Qt.RoundCap))
        p.drawPath(path)

    x, y, angle = v["pose"]
    line(v["trail"] + [[x, y]], "#54f5c8", Qt.SolidLine)
    if live:
        line([[x, y]] + v["path"], "#ffc55b", Qt.DashLine)
        p.setPen(QPen(QColor("#ffca69"), 2))
        for q in v["candidates"]:
            p.drawEllipse(pt(*q), 3.0, 3.0)
        if v["goal"]:
            p.drawEllipse(pt(*v["goal"]), 8.0, 8.0)
    p.setPen(QPen(QColor("#54f5c8"), 2))
    p.setBrush(QColor("#0d4f55"))
    p.drawEllipse(pt(0, 0), 5.0, 5.0)
    p.save()
    p.translate(pt(x, y))
    p.rotate(-math.degrees(angle))
    p.setPen(QPen(QColor("#14263a"), 1))
    p.setBrush(QColor("#ffffff"))
    size = 12 if large else 8
    p.drawPolygon(
        QPolygonF(
            [
                QPointF(size, 0),
                QPointF(-size * 0.7, -size * 0.7),
                QPointF(-size * 0.4, 0),
                QPointF(-size * 0.7, size * 0.7),
            ]
        )
    )
    p.restore()
    p.setFont(QFont("Noto Sans CJK SC", 11 if large else 9, QFont.Medium))
    p.setPen(QColor("#8cfadc"))
    p.drawText(15, 24, "DimOS   /   " + ("实时建图" if live else "地图快照"))
    p.setPen(QColor("#e9f6ff"))
    p.drawText(
        QRectF(0, 5, w - 16, 28),
        Qt.AlignRight | Qt.AlignVCenter,
        f"{v['area']:.1f} m²    ·    "
        + (f"{v['scans']} 帧" if live else f"{v['points']:,} 点"),
    )
    if large:

        def screen(xyz):
            q = pt(*xyz[:2])
            return q.x(), q.y()

        draw_labels(p, w, h, v.get("labels", {}), screen)
        p.drawText(
            18, h - 19, "浅蓝  障碍物     深蓝  未知     青绿  轨迹     橙色  探索目标"
        )
    else:
        p.drawText(14, h - 12, "点击放大    ·    " + str(v["points"]) + " 点")
    p.setPen(QPen(QColor("#d4ecff"), 2))
    p.drawLine(QPointF(w - 16 - scale, h - 15), QPointF(w - 16, h - 15))
    p.drawText(
        QRectF(w - 86 - scale, h - 27, 63, 22), Qt.AlignRight | Qt.AlignVCenter, "1 m"
    )
    p.restore()
