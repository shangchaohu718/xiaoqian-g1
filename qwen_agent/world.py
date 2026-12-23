"""Native continuous G1 lab. The GUI never owns a MuJoCo state or issues joint targets."""

import json
import mmap
import os
import struct
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path

from engine import RUNTIME, Engine, ModelBusy
from home_language import recall, refer
from home_layout import SURVEY, TOUR
from map_archive import MAP_JOBS
from PyQt5.QtCore import (
    QProcess,
    QRectF,
    QStandardPaths,
    Qt,
    QThread,
    QTimer,
    QUrl,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QTextCursor,
)
from PyQt5.QtNetwork import QLocalServer, QLocalSocket
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QShortcut,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from radar_view import paint_map
from visual_memory import Gallery, memory_command
from world_agent import interpret, review, review_key, shortcut
from world_frames import EH, EW, EYE_OFFSET, FRAME_BYTES, H, W

HERE = Path(__file__).resolve().parent

STYLE = """
QWidget {font: 15px 'Noto Sans CJK SC';color:#25263c;background:#f6f7fc}
QLabel#heading {font-size:22px;font-weight:700}
QLabel#hint {color:#666882;font-size:13px}
QLabel#status {color:#5a42bb;font-size:14px;font-weight:600}
QPushButton {background:#fff;border:1px solid #dcddeb;border-radius:10px;padding:9px 13px;font-size:14px}
QPushButton:hover {border-color:#9072ed;background:#eee9ff}
QPushButton:pressed {background:#dbd0ff}
QPushButton:disabled {color:#9b98aa;background:#eeeef6}
QPushButton#main {background:#6546d4;color:white;border:none;font-weight:600}
QPushButton#main:hover {background:#5030b9}
QPushButton#stop {background:#fff0ed;border:1px solid #ffd2cc;color:#a63126}
QTextEdit,QLineEdit {background:white;border:1px solid #dedfec;border-radius:13px;padding:10px;selection-background-color:#d5cbfe;selection-color:#25263c}
QLineEdit:focus {border-color:#8066df}
QFrame#stats {background:#eaeaf7;border-radius:12px}
QFrame#stats QLabel {background:transparent}
QScrollBar:vertical {width:7px;background:transparent}
QScrollBar::handle:vertical {background:#cccddd;border-radius:3px;min-height:18px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
"""
PHASE = {"riding": "站立 / 移动", "locked": "已失衡"}
KEYS = {
    Qt.Key_W: [0.52, 0, 0],
    Qt.Key_S: [-0.23, 0, 0],
    Qt.Key_A: [0, 0.24, 0],
    Qt.Key_D: [0, -0.24, 0],
    Qt.Key_Q: [0, 0, 0.55],
    Qt.Key_E: [0, 0, -0.55],
}


def label(text="", style=""):
    return QLabel(text, objectName=style)


def button(text, fn, style=""):
    b = QPushButton(text, objectName=style)
    b.setCursor(Qt.PointingHandCursor)
    b.setFocusPolicy(Qt.NoFocus)
    b.clicked.connect(lambda _: fn())
    return b


class Canvas(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.setMinimumSize(525, 340)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.CrossCursor)
        self.frame = QImage()
        self.box = None
        self.stroke = None
        self.rect_img = QRectF()
        self.preview = ""
        self.error = ""

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 18, 18)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor("#16293b"))
        p.setPen(Qt.white)
        if self.frame.isNull() or self.error:
            p.drawText(
                self.rect(),
                Qt.AlignCenter,
                self.error or "正在加载 G1 步行策略…",
            )
            return
        if self.win.map_mode == 2:
            paint_map(
                p, self.rect(), self.win.state["radar"], self.win.survey_live(), True
            )
            return
        area = self.frame.size().scaled(self.size(), Qt.KeepAspectRatio)
        w, h = area.width(), area.height()
        self.rect_img = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        p.drawImage(self.rect_img, self.frame)
        p.translate(self.rect_img.topLeft())
        s = self.win.state
        p.setFont(QFont("Noto Sans CJK SC", 10, QFont.Medium))
        if s.get("path"):
            path = QPainterPath()
            for i, (u, v) in enumerate([s["feet"], *s["path"]]):
                (path.lineTo if i else path.moveTo)(u * w, v * h)
            p.setPen(QPen(QColor(25, 45, 64, 148), 5, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(path)
            p.setPen(QPen(QColor("#91fff0"), 2.5, Qt.DashLine, Qt.RoundCap))
            p.drawPath(path)
        for title, (u, v) in {**s["landmarks"], **s["boxes"]}.items():
            if not 0 < u < 1 or not 0 < v < 1:
                continue
            x, y = int(u * w), int(v * h + (0.074 if title in s["boxes"] else 0.05) * h)
            if title == "粉箱" and self.win.home and not s["hands"]:
                x, y = int(u * w) - 48, int(v * h)
            p.setPen(Qt.NoPen)
            room_tag = self.win.home and title in s["landmarks"] and title != "起点"
            p.setBrush(
                QColor("#08796f")
                if room_tag and title == s.get("room")
                else QColor(8, 17, 37, 188)
            )
            r = max(23, p.fontMetrics().horizontalAdvance(title) // 2 + 10)
            p.drawRoundedRect(x - r, y - 11, 2 * r, 22, 7, 7)
            p.setPen(Qt.white)
            p.drawText(x - r, y - 11, 2 * r, 22, Qt.AlignCenter, title)
        if s["goal"]:
            u, v = s["goal"]
            p.setPen(QPen(QColor("#69fce6"), 2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(int(u * w) - 19, int(v * h) - 12, 38, 24)
        if self.stroke:
            (a, b), (u, v) = self.stroke
            p.setPen(QPen(QColor("#ffc665"), 4, Qt.SolidLine, Qt.RoundCap))
            p.setBrush(Qt.NoBrush)
            p.drawLine(int(a * w), int(b * h), int(u * w), int(v * h))
            p.drawEllipse(int(u * w) - 6, int(v * h) - 6, 12, 12)
        p.resetTransform()
        state = "已暂停" if s["paused"] else "实时仿真"
        if s["phase"] == "locked":
            state = "已失衡"
        text = self.preview or f"{state}    {s['t']:.1f} s    ·    {s['speed']:.2f}×"
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 18, 40, 213))
        p.drawRoundedRect(
            15, 15, p.fontMetrics().horizontalAdvance(text) + 30, 32, 13, 13
        )
        p.setPen(QColor("#9affdf"))
        p.drawText(30, 36, text)

    def uv(self, event):
        r = self.rect_img
        if not r.contains(event.localPos()):
            return None
        return [(event.x() - r.x()) / r.width(), (event.y() - r.y()) / r.height()]

    def mousePressEvent(self, e):
        if self.win.map_mode == 2:
            if e.button() == Qt.RightButton:
                self.win.halt()
            else:
                self.win.toggle_map()
            return
        uv = self.uv(e)
        if not uv or self.preview:
            return
        if e.button() == Qt.RightButton:
            self.win.halt()
            return
        if e.button() != Qt.LeftButton:
            return
        u, v = self.win.state["torso"]
        if abs(u - uv[0]) < 0.025 and abs(v - uv[1]) < 0.06:
            self.stroke = [uv, uv]
            self.setCursor(Qt.ClosedHandCursor)
            return
        self.win.invalidate()
        for k, (u, v) in self.win.state.get("boxes", {}).items():
            if abs(u - uv[0]) < 0.042 and abs(v - uv[1]) < 0.066:
                if k == "粉箱" and self.win.state["hands"]:
                    return
                if k == "粉箱":
                    self.win.submit(["工作台"])
                    return
                self.box = k
                self.setCursor(Qt.ClosedHandCursor)
                self.mouseMoveEvent(e)
                return
        self.win.send(op="goto", uv=uv)

    def mouseMoveEvent(self, e):
        uv = self.uv(e)
        if self.stroke and uv:
            self.stroke[1] = uv
            self.update()
        if self.box and uv:
            self.win.send(op="drag", box=self.box, uv=uv)

    def mouseReleaseEvent(self, e):
        if self.stroke:
            self.stroke[1] = self.uv(e) or self.stroke[1]
            self.win.send(op="push", stroke=self.stroke)
            self.stroke = None
            self.setCursor(Qt.CrossCursor)
            self.update()
        if self.box:
            self.win.send(op="release")
            self.box = None
            self.setCursor(Qt.CrossCursor)

    def wheelEvent(self, e):
        self.win.send(op="zoom", delta=-0.35 if e.angleDelta().y() > 0 else 0.35)


class HeadView(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.frame = QImage()
        self.setMinimumHeight(128)
        self.setMaximumHeight(240)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 14, 14)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor("#14263a"))
        if self.win.map_mode == 1:
            paint_map(p, self.rect(), self.win.state["radar"], self.win.survey_live())
            return
        if self.frame.isNull():
            return
        size = self.frame.size().scaled(self.size(), Qt.KeepAspectRatio)
        x, y = (self.width() - size.width()) / 2, (self.height() - size.height()) / 2
        p.drawImage(QRectF(x, y, size.width(), size.height()), self.frame)
        for a, b, c, d in self.win.state["view"].values():
            p.setPen(QPen(QColor("#98ffcf"), 1.4))
            p.drawRect(
                QRectF(
                    x + a * size.width() / EW,
                    y + b * size.height() / EH,
                    (c - a) * size.width() / EW,
                    (d - b) * size.height() / EH,
                )
            )
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(9, 24, 41, 200))
        p.drawRoundedRect(9, 8, 105, 24, 8, 8)
        p.setPen(Qt.white)
        p.setFont(QFont("Noto Sans CJK SC", 9))
        p.drawText(9, 8, 105, 24, Qt.AlignCenter, "G1 视野 · RGB-D")

    def mousePressEvent(self, e):
        if self.win.map_mode == 1:
            self.win.toggle_map()


class Planner(QThread):
    output = pyqtSignal(object)
    progress = pyqtSignal(int, str)

    def __init__(self, window, question, key=None):
        super().__init__(window)
        self.window = window
        self.question = question
        self.key = key
        self.token = window.token
        self.cancel = threading.Event()

    def report(self, kind, value):
        if self.cancel.is_set():
            return
        if kind == "status":
            self.progress.emit(self.token, value)
        elif kind == "tool":
            hint = {
                "observe_world": "查看最新观测",
                "skill_history": "查阅任务记录",
                "choose_next": "核对下一步选择",
                "queue_mission": "检查技能计划",
            }.get(value["name"])
            if hint:
                self.progress.emit(self.token, "Qwen-Agent · " + hint)

    def run(self):
        try:
            if self.key:
                choice = review(
                    self.window.engine,
                    lambda: self.window.state,
                    self.key,
                    self.cancel,
                    self.report,
                )
                self.output.emit((choice, ""))
                return
            result = interpret(
                self.window.engine,
                self.question,
                lambda: self.window.state,
                self.cancel,
                self.report,
                list(self.window.history),
            )
        except ModelBusy as e:
            result = ("本地策略", str(e)) if self.key else ([], str(e))
        except Exception as e:  # noqa: BLE001 - contain provider errors inside the Qt worker
            result = (None if self.key else [], str(e)[:180])
        self.output.emit(result)


class Window(QWidget):
    def __init__(self, home=False):
        super().__init__()
        self.home = home
        self.subject = None
        self.map_mode = 0
        title = "G1 室内世界 · Qwen-Agent" if home else "G1 常驻世界"
        self.setWindowTitle("小千 · " + title)
        self.setWindowIcon(QIcon(str(HERE / "xiaoqian.svg")))
        self.resize(1420, 850)
        self.setMinimumSize(1100, 720)
        self.state = {}
        self.gallery = Gallery(self) if home else None
        self.indexed = None
        self.seen = []
        self.token = 0
        self.last_review = None
        self.worker = None
        self.history = deque(maxlen=3)
        self.engine = Engine(world=True)
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self.engine.stop)
        self.closing = False
        self.key = None
        self.canvas = Canvas(self)
        self.controls = []
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(14)
        head = QHBoxLayout()
        head.addWidget(label("小千   /   " + title, "heading"))
        head.addSpacing(12)
        head.addWidget(label("G1 步行    ·    MuJoCo    ·    仅本机仿真", "hint"))
        head.addStretch()
        if home:
            self.last_cloud = next(
                (
                    f.parent
                    for f in sorted(
                        (RUNTIME / "maps").glob("*/cloud.ply"), reverse=True
                    )
                    if (f.parent / "survey.npz").is_file()
                ),
                None,
            )
            self.cloud_button = button("上次点云", self.show_cloud)
            self.cloud_button.setVisible(bool(self.last_cloud))
            head.addWidget(self.cloud_button)
            self.map_toggle = button("雷达地图", self.toggle_map)
            self.folder = button("地图文件", self.open_map)
            for control in (self.map_toggle, self.folder):
                head.addWidget(control)
                control.hide()
        self.status = label("加载中", "status")
        head.addWidget(self.status)
        self.pause = button("暂停", lambda: self.send(op="pause"))
        self.reset = button("重置世界", lambda: self.reset_world("reset"))
        self.stop = button("停止任务   Esc", self.halt, "stop")
        for b in (self.pause, self.reset, self.stop):
            head.addWidget(b)
            self.controls.append(b)
        root.addLayout(head)
        panels = QHBoxLayout()
        panels.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.canvas, 1)
        left.addWidget(
            label(
                "点地面移动   ·   拖箱子或绿球   ·   拖胸口推它   ·   滚轮缩放   ·   W S 前后   A D 横移   Q E 转向"
                if home
                else "点地面移动   ·   拖红蓝箱   ·   点粉箱去工作台   ·   拖住胸口松手推它   ·   滚轮缩放   ·   W S 前后   A D 横移   Q E 转向",
                "hint",
            )
        )
        stats = QFrame(objectName="stats")
        strip = QHBoxLayout(stats)
        self.stats = []
        for name in ("G1 位置 / m", "骨盆高度", "朝向", "距目标", "控制方式"):
            col = QVBoxLayout()
            col.setSpacing(3)
            col.addWidget(label(name, "hint"))
            self.stats.append(label("—", "status"))
            col.addWidget(self.stats[-1])
            strip.addLayout(col)
        left.addWidget(stats)
        bar = QHBoxLayout()
        for text, fn in [
            ("转身", lambda: self.submit(["转身"])),
            ("回起点", lambda: self.submit(["起点"])),
            ("轻推", lambda: self.send(op="push")),
            ("用力推", lambda: self.send(op="push", strong=True)),
            (
                "巡检三件物品",
                lambda: self.submit(
                    ["书房", "蓝箱", "储物间", "红箱", "客厅", "绿球", "起点"]
                ),
            )
            if home
            else ("到绿点", lambda: self.submit(["绿点"])),
        ]:
            b = button(text, fn)
            self.controls.append(b)
            bar.addWidget(b)
        if home:
            self.visual = button("视觉记忆", self.gallery.open_gallery, "main")
            bar.addWidget(self.visual)
            self.controls.append(self.visual)
        left.addLayout(bar)
        panels.addLayout(left, 7)
        right = QVBoxLayout()
        right.setSpacing(10)
        self.sensor = HeadView(self)
        right.addWidget(self.sensor, 5)
        self.mission = label("初始化世界…", "status")
        self.mission.setWordWrap(True)
        self.positions = label("等待相机观测", "hint")
        self.positions.setWordWrap(True)
        right.addWidget(self.mission)
        right.addWidget(self.positions)
        self.events = QTextEdit()
        self.events.setReadOnly(True)
        self.events.document().setMaximumBlockCount(320)
        self.events.setPlaceholderText("这里会显示到点检查、路线变化和执行结果。")
        right.addWidget(self.events, 4)
        self.examples = QGridLayout()
        for i, (text, steps) in enumerate(
            [
                ("自主探索", [SURVEY]),
                ("去书架", ["书架"]),
                ("物品记忆", []),
                ("书房找蓝箱", ["书房", "蓝箱"]),
                ("储物间找红箱", ["储物间", "红箱"]),
                ("跟随绿球", ["跟随绿球"]),
                ("预设巡检", TOUR),
                ("去沙发", ["沙发"]),
            ]
            if home
            else [
                ("去红箱", ["红箱"]),
                ("去蓝箱", ["蓝箱"]),
                ("巡检后返回", ["红箱", "蓝箱", "起点"]),
                ("持续跟随红箱", ["跟随红箱"]),
            ]
        ):
            b = button(
                text,
                lambda steps=steps: (
                    self.submit(steps)
                    if steps
                    else self.log("小千   " + recall("记忆", self.state))
                ),
            )
            if home and steps == [SURVEY]:
                b.setObjectName("main")
                b.setToolTip("从当前站位开始雷达建图，探索结束后自行返回这里")
            self.examples.addWidget(b, i // 2, i % 2)
            self.controls.append(b)
        right.addLayout(self.examples)
        self.agent_hint = (
            "短指令直接执行 · 输入「自主执行 …」让小千逐步复核"
            if home
            else "短指令直接执行，复杂指令由本机 Qwen4 规划"
        )
        self.agent = label(self.agent_hint, "hint")
        self.agent.setWordWrap(True)
        right.addWidget(self.agent)
        self.entry = QLineEdit()
        self.entry.setMaxLength(360)
        self.entry.setPlaceholderText(
            "查找沙发 / 返回拍摄点 / 去书房" if home else "去红箱，再回到起点"
        )
        self.entry.returnPressed.connect(self.ask)
        row = QHBoxLayout()
        row.addWidget(self.entry, 1)
        self.go = button("发送", self.ask, "main")
        row.addWidget(self.go)
        self.controls += [self.entry, self.go]
        right.addLayout(row)
        panels.addLayout(right, 3)
        root.addLayout(panels, 1)
        QShortcut("Escape", self, activated=self.halt)
        self.repeat = QTimer(self)
        self.repeat.setInterval(85)
        self.repeat.timeout.connect(self.drive)
        self.enable(False)
        self.tmp = tempfile.TemporaryDirectory(dir=RUNTIME, prefix="world-")
        path = Path(self.tmp.name) / "frame.rgb"
        with path.open("w+b") as f:
            f.truncate(FRAME_BYTES)
            self.buf = mmap.mmap(f.fileno(), 0)
        self.proc = QProcess(self)
        self.proc.setStandardErrorFile(
            str(RUNTIME / ("pickup-body.log" if home else "world-body.log"))
        )
        self.proc.readyReadStandardOutput.connect(self.receive)
        self.proc.finished.connect(self.exited)
        self.proc.errorOccurred.connect(self.proc_error)
        self.proc.start(
            str(HERE / "world_body.sh"),
            [str(HERE / "world_server.py"), str(path)] + (["--home"] if home else []),
        )

    def survey_live(self):
        steps = self.state.get("steps", [])
        return bool(steps and steps[0] in (SURVEY, *MAP_JOBS.values()))

    def show_cloud(self):
        from radar_cloud import Cloud

        try:
            viewer = Cloud(self.last_cloud, self)
            viewer.show()
        except (OSError, ValueError, KeyError) as exc:
            self.log(f"点云打开失败，{exc}")

    def open_map(self):
        saved = self.state.get("radar", {}).get("saved")
        if saved:
            QDesktopServices.openUrl(QUrl.fromLocalFile(saved))

    def toggle_map(self):
        if not self.state.get("radar"):
            return
        self.release_pointer()
        self.map_mode = {0: 2, 1: 2, 2: 1 if self.survey_live() else 0}[self.map_mode]
        self.map_toggle.setText("返回实景" if self.map_mode == 2 else "雷达地图")
        self.sensor.update()
        self.canvas.update()

    def enable(self, value):
        for control in self.controls:
            control.setEnabled(value)

    def send(self, **packet):
        payload = (json.dumps(packet) + "\n").encode()
        sent = self.proc.state() == QProcess.Running and self.proc.write(
            payload
        ) == len(payload)
        if not sent and packet["op"] == "plan":
            self.log("发送失败 · 请检查仿真连接")
        return sent

    def log(self, text):
        self.events.moveCursor(QTextCursor.End)
        self.events.insertPlainText(str(text) + "\n")
        self.events.verticalScrollBar().setValue(
            self.events.verticalScrollBar().maximum()
        )

    def invalidate(self):
        self.token += 1
        if review_key(self.state):
            self.last_review = review_key(self.state)
            self.send(op="stop")
        self.key = None
        self.repeat.stop()
        if self.worker:
            self.worker.cancel.set()
            if self.engine.running():
                self.engine.process.terminate()

    def release_pointer(self):
        self.canvas.stroke = self.canvas.box = None
        self.canvas.setCursor(Qt.CrossCursor)
        self.send(op="release")

    def halt(self):
        self.invalidate()
        self.release_pointer()
        self.send(op="stop")
        self.canvas.setFocus()

    def reset_world(self, op):
        self.invalidate()
        self.release_pointer()
        self.history.clear()
        self.subject = None
        self.send(op=op)
        self.canvas.setFocus()

    def submit(self, steps, supervised=False):
        self.invalidate()
        if self.home:
            _, self.subject = refer(",".join(steps))
        self.send(op="plan", steps=steps, supervised=supervised, confirm=supervised)
        self.canvas.setFocus()

    def keyPressEvent(self, e):
        if e.key() in KEYS and self.state and not self.entry.hasFocus():
            if not e.isAutoRepeat():
                self.invalidate()
                self.key = e.key()
                self.drive()
                self.repeat.start()
        else:
            super().keyPressEvent(e)

    def drive(self):
        if self.key and self.isActiveWindow() and not self.entry.hasFocus():
            self.send(op="move", v=KEYS[self.key])
        else:
            self.repeat.stop()
            self.key = None

    def keyReleaseEvent(self, e):
        if self.key == e.key() and not e.isAutoRepeat():
            self.key = None
            self.repeat.stop()
            self.send(op="move", v=[0, 0, 0])

    def receive(self):
        latest = None
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine()).decode(errors="replace")
            if line.startswith("@world "):
                latest = json.loads(line[7:])
        if not latest:
            return
        if not self.state:
            self.enable(True)
        prior = self.state
        self.state = s = latest
        if self.home:
            if (
                s.get("memory_warning")
                and prior.get("memory_warning") != s["memory_warning"]
            ):
                self.log(s["memory_warning"])
            v = s["radar"]
            if not v:
                self.map_mode = 0
            elif not prior.get("radar") and self.survey_live():
                self.map_mode = 1
            elif not self.survey_live() and self.map_mode == 1:
                self.map_mode = 0
            self.map_toggle.setVisible(bool(v))
            self.map_toggle.setText("返回实景" if self.map_mode == 2 else "雷达地图")
            self.folder.setVisible(bool(v.get("saved")))
            if v.get("saved"):
                self.last_cloud = Path(v["saved"])
                if self.indexed != self.last_cloud:
                    self.indexed = self.last_cloud
                    self.gallery.new_map(self.last_cloud)
                self.cloud_button.show()
            self.cloud_button.setText("三维点云" if v.get("saved") else "上次点云")
        self.canvas.preview = ""
        seq = struct.unpack_from("Q", self.buf)[0]
        if seq == s["seq"]:
            frame = QImage(
                self.buf[8:EYE_OFFSET], W, H, W * 3, QImage.Format_RGB888
            ).copy()
            eye = QImage(
                self.buf[EYE_OFFSET:], EW, EH, EW * 3, QImage.Format_RGB888
            ).copy()
            if seq == struct.unpack_from("Q", self.buf)[0]:
                self.canvas.frame = frame
                self.sensor.frame = eye
                self.sensor.update()
        self.canvas.update()
        self.pause.setText("继续" if s["paused"] else "暂停")
        phase = PHASE[s["phase"]]
        if self.home:
            phase = s["room"] + " · " + phase
        self.status.setText("已暂停" if s["paused"] else phase)
        x, y, z = s["pos"]
        for field, text in zip(
            self.stats,
            [
                f"{x:.2f} , {y:.2f}",
                f"{z:.2f} m",
                f"{s['yaw']:.0f}°",
                f"{s['dist']:.2f} m" if s["dist"] is not None else "—",
                "步行",
            ],
        ):
            field.setText(text)
        if s["phase"] == "locked":
            task = "失去平衡，请重置世界"
        else:
            task = (
                s["status"]
                + "   "
                + " → ".join(["✓ " + k for k in s["done"]] + s["steps"])
            )
        if self.survey_live() and s["phase"] != "locked":
            task = s["status"]
        self.mission.setText(task)
        names = "、".join(s["visible"]) or ("暂无" if self.home else "未识别到箱子")
        if self.home and self.survey_live() and s["radar"]:
            v = s["radar"]
            a, b = v["pose"][:2]
            info = f"雷达定位  {a:.2f}, {b:.2f} m    已观测 {v['area']:.1f} m²\n点云  {v['points']:,} 点    当前视野  {names}"
        elif self.home:
            known = (
                "   ".join(k + "·" + v for k, v in s["places"].items()) or "等待探索"
            )
            info = f"已到访 {len(s['visited'])}/3    视野  {names}\n记忆  {known}"
        else:
            memory = "、".join(n for n in s["seen"] if n not in s["visible"])
            info = "当前看到  " + names + ("    记忆  " + memory if memory else "")
        self.positions.setText(info)
        if self.seen != s["events"]:
            new = s["events"]
            overlap = max(
                i
                for i in range(min(len(new), len(self.seen)) + 1)
                if not i or self.seen[-i:] == new[:i]
            )
            for entry in new[overlap:]:
                self.log(entry)
            self.seen = new
        key = review_key(s)
        if (
            key
            and key != self.last_review
            and not self.worker
            and not s["paused"]
            and not self.closing
        ):
            self.last_review = key
            self.plan_async("", key)

    def show_progress(self, token, message):
        if (
            self.token == token
            and self.worker
            and (not self.worker.key or self.worker.key == review_key(self.state))
        ):
            self.agent.setText(message + " · Esc 可取消")

    def plan_async(self, q, key=None):
        self.idle.stop()
        self.agent.setText(
            "Qwen-Agent 正在复核结果，Esc 可取消"
            if key
            else "小千正在观察和规划，Esc 可取消"
        )
        self.worker = Planner(self, q, key)
        self.worker.progress.connect(self.show_progress)
        self.worker.output.connect(self.answer)
        self.worker.finished.connect(self.complete)
        self.worker.start()

    def ask(self):
        q = self.entry.text().strip()
        if not q:
            return
        force_agent = False
        if self.home:
            if request := memory_command(q):
                self.entry.clear()
                self.log("你   " + q)
                self.gallery.command(*request)
                return
            if q in ("任务记录", "任务经验", "上次任务", "最近任务"):
                self.entry.clear()
                rows = self.state.get("experience", [])
                self.log("你   " + q)
                self.log(
                    "小千   "
                    + (
                        "\n".join(
                            f"{r['skill']} · {r['strategy']} · {r['result']} · {r['detail']}"
                            for r in rows[-5:]
                        )
                        or "暂无记录"
                    )
                )
                return
            if q.startswith("自主执行"):
                q = q[4:].lstrip(" ，,：:")
                if not q:
                    self.log("小千   例如「自主执行 去书房，然后回起点」")
                    return
                force_agent = True
            q, self.subject = refer(q, self.subject)
            answer = recall(q, self.state)
            if answer:
                self.entry.clear()
                self.log("你   " + q)
                self.log("小千   " + answer)
                return
        steps = shortcut(q, self.home)
        if self.worker and not steps:
            self.agent.setText("正在规划，先按 Esc 取消或直接发送短指令")
            return
        self.entry.clear()
        self.log("你   " + ("自主执行 " if force_agent else "") + q)
        if steps == ["停止"]:
            self.halt()
        elif steps == ["观察"]:
            self.log(self.mission.text() + " · " + self.positions.text())
        elif steps:
            self.submit(steps, supervised=force_agent)
        else:
            self.invalidate()
            if self.state.get("supervised") and self.state.get("steps"):
                self.send(op="stop")
            self.plan_async(q)

    def answer(self, result):
        if self.worker.token != self.token:
            return
        steps, text = result
        if self.worker.key:
            if self.worker.key != review_key(self.state):
                return
            epoch, uid, serial = self.worker.key
            if steps == "本地策略":
                self.log("显存忙 · 改用本地策略，仅限当前任务")
            elif text:
                self.log("复核失败 · " + text)
            self.send(
                op="review", epoch=epoch, id=uid, serial=serial, choice=steps or "停止"
            )
            return
        if steps:
            if self.home:
                _, self.subject = refer(",".join(steps))
            if not self.send(op="plan", steps=steps, supervised=self.home):
                return
            text = "规划建议（执行结果见仿真记录） " + " → ".join(steps)
        else:
            self.log("小千   " + text)
        self.history.append((self.worker.question, text))

    def complete(self):
        self.worker.deleteLater()
        self.worker = None
        self.agent.setText(self.agent_hint)
        self.idle.start(300000)
        if self.closing:
            self.close()

    def proc_error(self, error):
        if error == QProcess.FailedToStart:
            self.exited()

    def exited(self, *args):
        if self.closing:
            return
        self.invalidate()
        self.enable(False)
        log_name = "pickup-body.log" if self.home else "world-body.log"
        self.canvas.error = f"仿真进程已退出，请查看 {log_name}"
        self.log(self.canvas.error)
        self.status.setText("未连接")
        self.canvas.update()

    def closeEvent(self, event):
        self.closing = True
        self.invalidate()
        if self.worker:
            event.ignore()
            return
        self.engine.stop()
        if self.gallery:
            self.gallery.shutdown()
        self.send(op="exit")
        if not self.proc.waitForFinished(1400):
            self.proc.terminate()
            if not self.proc.waitForFinished(1000):
                self.proc.kill()
                self.proc.waitForFinished(1000)
        self.buf.close()
        self.tmp.cleanup()
        event.accept()


def main():
    os.umask(0o077)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    home = "--home" in sys.argv
    name = QStandardPaths.writableLocation(QStandardPaths.RuntimeLocation) + (
        "/xiaoqian-walk-home" if home else "/xiaoqian-walk-world"
    )
    sock = QLocalSocket()
    sock.connectToServer(name)
    if sock.waitForConnected(400):
        return 0
    server = QLocalServer()
    server.removeServer(name)
    if not server.listen(name):
        raise RuntimeError(server.errorString())
    win = Window(home)

    def show():
        server.nextPendingConnection().deleteLater()
        if win.isMinimized():
            win.showNormal()
        win.raise_()
        win.activateWindow()

    server.newConnection.connect(show)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
