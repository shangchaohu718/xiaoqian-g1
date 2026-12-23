"""Projected labels for both the live, planar survey and the orbitable 3D cloud."""

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPen


def draw_labels(p, w, h, labels, project):
    p.save()
    p.setFont(QFont("Noto Sans CJK SC", 10, QFont.Medium))
    boxes = []
    colors = {
        "红箱": "#ff8776",
        "蓝箱": "#7ec6ff",
        "绿球": "#7aff9c",
        "粉箱": "#fda3eb",
    }
    for name in sorted(labels, key=lambda k: k not in colors):
        mark = labels[name]
        x, y = project(mark["xyz"])
        if not (4 < x < w - 4 and 36 < y < h - 34):
            continue
        pt = QPointF(x, y)
        col = QColor(colors.get(name, "#d5eefc"))
        title = name + (" · 历史" if mark.get("historical") else "")
        tw = p.fontMetrics().horizontalAdvance(title) + 18
        for dx, dy in [
            (12, -34),
            (-tw - 12, -34),
            (12, 10),
            (-tw - 12, 10),
            (16, -63),
            (-tw - 16, 40),
        ]:
            rect = QRectF(x + dx, y + dy, tw, 24)
            if not QRectF(5, 33, w - 10, h - 72).contains(rect) or any(
                rect.adjusted(-4, -4, 4, 4).intersects(r) for r in boxes
            ):
                continue
            boxes.append(rect)
            p.setPen(QPen(col, 1.1))
            p.drawLine(pt, rect.center())
            p.setBrush(col)
            p.drawEllipse(pt, 3.0, 3.0)
            p.setBrush(QColor(9, 26, 46, 243))
            p.drawRoundedRect(rect, 7, 7)
            p.drawText(rect, Qt.AlignCenter, title)
            break
    p.restore()
