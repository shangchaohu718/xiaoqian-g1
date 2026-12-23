"""Indoor decisions are bounded by the current mission and actual simulator evidence."""

import json
import time
from pathlib import Path

from home_memory import write_json
from world_plan import ZERO, Mission


class Experience:
    """Bounded, local skill outcomes. Never store prompts or model-generated text."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.rows = []
        self.warning = ""
        if self.path and self.path.exists():
            try:
                rows = json.loads(self.path.read_text())
                if not isinstance(rows, list):
                    raise TypeError
                self.rows = [
                    row
                    for row in rows[-48:]
                    if isinstance(row, dict)
                    and all(
                        isinstance(row.get(k), str)
                        for k in ("skill", "result", "detail", "strategy")
                    )
                ]
            except (OSError, TypeError, ValueError):
                self.warning = "任务记录无法读取，本次只保存在内存中"
                self.path = None

    def add(self, skill, result, detail, strategy):
        self.rows.append(
            {
                "skill": skill,
                "result": result,
                "detail": detail[:130],
                "strategy": strategy,
                "time": int(time.time()),
            }
        )
        self.rows = self.rows[-48:]
        if self.path:
            try:
                write_json(self.path, self.rows)
            except OSError:
                self.warning = "任务记录无法写入，本次只保存在内存中"
                self.path = None


class SupervisedMission(Mission):
    def __init__(self, experience=None):
        super().__init__()
        self.experience = experience or Experience()
        self.pending = None
        self.serial = 0
        self.supervised = False

    @property
    def strategy(self):
        return "逐步复核" if self.supervised else "常规"

    def stop(self, reason="已停止"):
        if self.queue:
            self.experience.add(self.queue[0], "中断", reason, self.strategy)
        self.pending = None
        self.supervised = False
        super().stop(reason)

    def offer(self, kind, detail, options):
        self.serial += 1
        self.pending = {
            "serial": self.serial,
            "kind": kind,
            "detail": detail,
            "options": [*options, "停止"],
            "tried": [],
        }
        self.waited = 0
        self.ready = False
        self.cmd[:] = 0
        self.path = []
        self.target = self.distance = None
        self.status = "等待小千决策"
        self.note(f"复核 · {kind} · {detail}")
        return ZERO

    def advance(self, detail):
        skill = self.queue[0]
        self.experience.add(skill, "通过", detail, self.strategy)
        super().advance(detail)
        if self.supervised and self.queue:
            return self.offer("下一步", f"{skill} · {detail}", ["继续"])
        return ZERO

    def resolve(self, serial, choice):
        gate = self.pending
        if not gate or serial != gate["serial"]:
            return False
        local = not self.supervised or choice == "本地策略"
        if choice == "本地策略":
            choice = gate["options"][0]
        if choice not in gate["options"]:
            return False
        self.pending = None
        source = "本地策略" if local else "Qwen-Agent"
        self.note(f"{source} · {choice}")
        if choice == "停止":
            self.stop("本轮停止 · " + gate["detail"])
            return True
        self.current = None
        self.dwell = self.elapsed = 0.0
        self.status = "执行中"
        return True

    def wait_for_decision(self, now, phase):
        self.clock = now
        self.waited += 1
        if phase != "riding":
            self.stop("等待决策时失去平衡")
        elif self.waited >= 50 * 180:
            self.stop("等待决策超时")
        return ZERO
