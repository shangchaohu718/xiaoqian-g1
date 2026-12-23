"""Start the local inference subprocess on demand."""

import json
import os
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from agent import LOCAL, ROOT

RUNTIME = ROOT / ".runtime/qwen_agent"
DEFAULT_MODEL = RUNTIME / "models/qwen.gguf"
MODEL = Path(os.environ.get("QWEN_GGUF", DEFAULT_MODEL)).expanduser()
LLAMA_SERVER = Path(
    os.environ.get("LLAMA_SERVER", RUNTIME / "vulkan/llama-server")
).expanduser()
ADDR = "127.0.0.1"


class ModelBusy(RuntimeError):
    """The simulation can still run local skills while VRAM is occupied."""


class Engine:
    process = None
    last = 0
    ready = False

    def __init__(self, *, world=False):
        self.world = world

    def running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.running():
            self.process.terminate()
            try:
                self.process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.ready = False

    def start(self, emit, cancelled=None):
        if self.running() and self.ready:
            return
        self.stop()
        if not MODEL.exists():
            raise RuntimeError("请用 QWEN_GGUF 指定本地 GGUF 文件，分片模型选第一片。")
        free = int(
            subprocess.check_output(
                [
                    "/usr/bin/nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=5,
            )
        )
        compact = self.world and free < 9000
        if self.world and free < 6800:
            raise ModelBusy(
                "显存较忙，小千暂时无法规划。仍可直接输入「红箱，挥手，起点」或点击场地。"
            )
        if not self.world and free < 12500:
            raise RuntimeError(
                "显存正忙。请等其他训练结束，空出约 12.3 GiB 后再发消息。"
            )
        emit(
            "status",
            "显存紧张，正在加载 Qwen4 低显存配置"
            if compact
            else "正在唤醒本地 Qwen4，首次加载约需半分钟…",
        )
        with socket.socket() as sock:
            sock.bind((ADDR, 0))
            port = sock.getsockname()[1]
        self.url = f"http://{ADDR}:{port}"
        self.key = secrets.token_hex(32)
        with (
            tempfile.NamedTemporaryFile(mode="w") as key,
            (RUNTIME / ("world-engine.log" if self.world else "engine.log")).open(
                "w"
            ) as log,
        ):
            key.write(self.key + "\n")
            key.flush()
            self.process = subprocess.Popen(
                [
                    str(LLAMA_SERVER),
                    "-m",
                    str(MODEL),
                    "-a",
                    "qwen4",
                    "--host",
                    ADDR,
                    "--port",
                    str(port),
                    "--api-key-file",
                    key.name,
                    "--offline",
                    "--no-webui",
                    "--no-mmproj",
                    "--jinja",
                    "--reasoning",
                    "off",
                    "-c",
                    "8192",
                    "-np",
                    "1",
                    "-t",
                    "8",
                    "-b",
                    "256",
                    "-ub",
                    "128",
                    "-ngl",
                    "99",
                    "-ncmoe",
                    "36" if compact else "28" if self.world else "19",
                    "-ot",
                    "per_layer_token_embd.*=CPU",
                    "-fit",
                    "off",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            for _ in range(360):
                if cancelled and cancelled.is_set():
                    self.stop()
                    raise RuntimeError("已停止加载。")
                if not self.running():
                    break
                try:
                    with LOCAL.open(self.url + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            self.ready = True
                            return
                except OSError:
                    pass
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(
            "模型加载失败，请检查显存和 .runtime/qwen_agent/engine.log。"
        )
