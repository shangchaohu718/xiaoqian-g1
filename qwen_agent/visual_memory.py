"""Native local CLIP browser. Searching never issues a movement command."""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from home_language import normalize
from map_archive import available, photo
from PyQt5.QtCore import QProcess, Qt, QTimer
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

HERE = Path(__file__).resolve().parent


def memory_command(message):
    text = normalize(message)
    action = {
        "视觉记忆": "open",
        "历史地图": "open",
        "下一张": "next",
        "上一张": "previous",
        "返回拍摄点": "view",
        "回到拍摄点": "view",
        "继续探索": "resume",
        "续建地图": "resume",
        "恢复地图": "locate",
        "重定位": "locate",
        "加载上次地图": "locate",
    }.get(text)
    if action:
        return action, ""
    match = re.fullmatch(
        r"(?:查找|搜照片|视觉查找|视觉搜索|搜索照片|CLIP搜索|以文搜图)[ ：:]*(.{1,80})",
        text,
        re.IGNORECASE,
    )
    if match:
        return "search", match[1].strip()
    return None


def btn(title, fn, primary=False):
    b = QPushButton(title, objectName="main" if primary else "")
    b.setAutoDefault(False)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(lambda _: fn())
    return b


class Gallery(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("小千 · 视觉记忆与历史地图")
        self.resize(670, 680)
        self.items = []
        self.paths = []
        self.selected = 0
        self.ticket = 0
        self.active = None
        self.pending = None
        self.process = QProcess(self)
        self.process.setStandardErrorFile(
            str(HERE.parent / ".runtime/qwen_agent/vision.log")
        )
        self.process.readyReadStandardOutput.connect(self.receive)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.error)
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self.process.closeWriteChannel)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(10)
        root.addWidget(QLabel("视觉记忆", objectName="heading"))
        bar = QHBoxLayout()
        self.maps = QComboBox()
        self.maps.setMinimumHeight(38)
        self.maps.currentIndexChanged.connect(self.changed)
        bar.addWidget(self.maps, 1)
        bar.addWidget(btn("重定位", lambda: self.navigate("locate")))
        bar.addWidget(btn("继续探索", lambda: self.navigate("resume")))
        root.addLayout(bar)
        search = QHBoxLayout()
        self.term = QLineEdit()
        self.term.setPlaceholderText("搜历史画面，如沙发、书架、绿球，或用英文描述")
        self.term.setMaxLength(80)
        self.term.returnPressed.connect(self.search)
        search.addWidget(self.term)
        search.addWidget(btn("搜索照片", self.search, True))
        root.addLayout(search)
        self.status = QLabel(objectName="status")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.preview = QLabel(alignment=Qt.AlignCenter)
        self.preview.setStyleSheet(
            "background:#111b30;color:#e0e7ff;border-radius:12px;"
        )
        self.preview.setMinimumSize(512, 320)
        root.addWidget(self.preview, 1)
        self.thumbs = QHBoxLayout()
        self.cards = []
        for i in range(4):
            b = btn("", lambda i=i: self.display(i))
            b.setFixedHeight(73)
            self.thumbs.addWidget(b)
            self.cards.append(b)
        root.addLayout(self.thumbs)
        foot = QHBoxLayout()
        foot.addWidget(
            QLabel("相似度仅供参考。请核对照片后再导航。", objectName="hint")
        )
        self.go = btn("返回拍摄点", lambda: self.navigate("view"), True)
        foot.addWidget(self.go)
        root.addLayout(foot)
        self.refresh()

    def current(self):
        i = self.maps.currentIndex()
        return self.paths[i] if 0 <= i < len(self.paths) else None

    def refresh(self, new=None):
        keep = new or self.current()
        self.paths = available()
        self.maps.blockSignals(True)
        self.maps.clear()
        for path in self.paths:
            stamp = (
                datetime.fromtimestamp(
                    path.stat().st_mtime
                    if len(path.name) != 19
                    else int(path.name) / 1e9,
                    tz=timezone.utc,
                )
                .astimezone()
                .strftime("%Y-%m-%d   %H:%M:%S")
            )
            self.maps.addItem(f"{stamp}    ·    {len(list(path.glob('eye-*.jpg')))} 张")
        if keep in self.paths:
            self.maps.setCurrentIndex(self.paths.index(keep))
        self.maps.blockSignals(False)
        self.changed()

    def changed(self):
        self.ticket += 1
        self.items = []
        self.go.setEnabled(False)
        for card in self.cards:
            card.hide()
        self.status.setText(
            "本地 CLIP · 输入关键词检索拍摄点"
            if self.current()
            else "请先完成一次自主探索"
        )
        self.preview.setText(
            "选择地图，搜索机器人拍到的画面"
            if self.current()
            else "旧版点云没有配套照片"
        )

    def reject(self):
        self.hide()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.win.halt()
            self.hide()
        else:
            super().keyPressEvent(event)

    def open_gallery(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.term.setFocus()

    def command(self, action, query=""):
        if action in ("view", "resume", "locate"):
            self.navigate(action)
            return
        self.open_gallery()
        if action == "search":
            self.term.setText(query)
            self.search()
        elif self.items and action in ("next", "previous"):
            self.display(
                (self.selected + (1 if action == "next" else -1)) % len(self.items)
            )

    def search(self):
        term = self.term.text().strip()
        if not term or not self.current():
            return
        self.changed()
        self.status.setText("搜索中 · 首次建库需要加载本地 CLIP")
        self.request(term)

    def new_map(self, path):
        if self.current() == path:
            return
        self.refresh(path)
        if self.current() == path:
            self.request("")

    def request(self, query):
        self.idle.stop()
        self.pending = (self.ticket, self.current().name, query)
        self.pump()

    def pump(self):
        if self.active or not self.pending:
            return
        if self.process.state() == QProcess.NotRunning:
            self.process.start(str(HERE / "radar.sh"), [str(HERE / "vision_index.py")])
        self.active = self.pending
        self.pending = None
        _, name, q = self.active
        self.process.write((json.dumps({"map": name, "query": q}) + "\n").encode())

    def receive(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine()).decode(errors="replace")
            if not line.startswith("@vision ") or not self.active:
                continue
            msg = json.loads(line[8:])
            valid = self.ticket == self.active[0]
            if "progress" in msg:
                if valid:
                    self.status.setText(msg["progress"])
                continue
            self.active = None
            if valid:
                if msg.get("error"):
                    self.status.setText(msg["error"])
                    self.win.log("视觉记忆 · " + msg["error"])
                elif msg["query"]:
                    self.items = msg["results"]
                    self.display(0)
                    self.win.log(
                        f"CLIP · 「{msg['query']}」找到 {len(self.items)} 张候选，未移动"
                    )
                else:
                    self.status.setText(f"已索引 {msg['count']} 张照片")
                    self.win.log("视觉记忆 · " + self.status.text())
            self.pump()
            if not self.active:
                self.idle.start(120000)

    def finished(self, *_):
        if self.active:
            self.active = None
            self.status.setText("视觉进程退出，请重新搜索")
        self.pump()

    def error(self, code):
        if code == QProcess.FailedToStart:
            self.active = None
            self.status.setText("无法启动本地视觉环境")

    def display(self, i):
        if not 0 <= i < len(self.items):
            return
        self.selected = i
        for j, b in enumerate(self.cards):
            b.setVisible(j < len(self.items))
            if j >= len(self.items):
                continue
            pm = QPixmap(str(photo(self.current(), self.items[j]["index"])))
            thumb = pm.scaled(99, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            b.setIcon(QIcon(thumb))
            b.setIconSize(thumb.size())
            b.setStyleSheet("border: 3px solid #6546d4;" if i == j else "")
            if j == i:
                self.preview.setPixmap(
                    pm.scaled(598, 374, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
                self.go.setEnabled(not pm.isNull())
        row = self.items[i]
        x, y, a = row["pose"]
        self.status.setText(
            f"候选 {i + 1} / {len(self.items)}   ·   相似度 {row['score']:.3f}   ·   拍摄位置 ({x:.2f}, {y:.2f}) m   ·   朝向 {math.degrees(a) % 360:.0f}°"
        )

    def navigate(self, mode):
        if not self.current() or (mode == "view" and not self.items):
            self.win.log(
                "请先选择历史地图和候选照片"
                if self.current()
                else "请先完成一次自主探索"
            )
            return
        i = self.items[self.selected]["index"] if mode == "view" else None
        self.win.invalidate()
        self.win.send(op="map_job", map=self.current().name, mode=mode, index=i)
        self.hide()
        self.win.canvas.setFocus()

    def shutdown(self):
        self.pending = None
        self.process.closeWriteChannel()
        if (
            self.process.state() != QProcess.NotRunning
            and not self.process.waitForFinished(800)
        ):
            self.process.terminate()
            if not self.process.waitForFinished(500):
                self.process.kill()
