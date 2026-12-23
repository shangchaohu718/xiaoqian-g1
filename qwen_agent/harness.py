"""Qwen-Agent bridge: framework-owned planning, tool dispatch and stream parsing."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

# The native app uses Ubuntu's PyQt5. Keep the agent libraries project-local.
LIB = Path(__file__).resolve().parents[1] / ".runtime/qwen_agent/framework"
if not (LIB / "qwen_agent/__init__.py").is_file():
    raise RuntimeError("缺少 Qwen-Agent，请运行 qwen_agent/install-framework.sh。")
sys.path.insert(0, str(LIB))
os.environ["QWEN_AGENT_MAX_LLM_CALL_PER_RUN"] = "5"
os.environ["QWEN_AGENT_DEFAULT_WORKSPACE"] = str(LIB.parent / "workspace")

import httpx
from openai import OpenAI
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm import ModelServiceError, TextChatAtOAI
from qwen_agent.tools import BaseTool


class LocalTool(BaseTool):
    """Only application-supplied tool objects are registered with FnCallAgent."""

    def __init__(self, schema, dispatch):
        self.name = schema["name"]
        self.description = schema["description"]
        self.parameters = {
            k: v for k, v in schema["parameters"].items() if k != "additionalProperties"
        }
        self.dispatch = dispatch
        super().__init__()

    def call(self, params, **kwargs):
        try:
            args = json.loads(params or "{}") if isinstance(params, str) else params
        except ValueError:
            return "需要有效的 JSON 参数。"
        if not isinstance(args, dict):
            return "参数必须为对象。"
        return self.dispatch(self.name, args)


def run(
    url, key, system, messages, schemas, execute, game, emit, *, decision_ready=None
):
    endpoint = urlsplit(url)
    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or not endpoint.port
    ):
        raise RuntimeError("只允许连接本机推理进程。")
    used = 0
    played = False

    def dispatch(name, args):
        nonlocal used, played
        if used >= 4:
            return "工具次数已用完，请直接回答。"
        used += 1
        is_game = name in ("start_game", "guess")
        if is_game and played:
            return "本轮已操作过，请等待玩家的下一次输入。"
        try:
            output = execute(name, args, game)
        except (ValueError, StopIteration, OSError, subprocess.SubprocessError):
            output = "工具不可用或参数不合法。"
        played |= is_game
        emit("tool", {"name": name, "args": args, "result": output})
        return output

    llm = TextChatAtOAI(
        {
            "model": "qwen4",
            "model_server": url + "/v1",
            "api_key": key,
            "generate_cfg": {
                "use_raw_api": True,
                "max_input_tokens": 6100,
                "max_tokens": 768,
                "temperature": 0.0 if decision_ready else 0.55,
                **({"tool_choice": "required"} if decision_ready else {}),
                "max_retries": 0,
            },
        }
    )
    # Pin the OpenAI-compatible transport to loopback, ignoring proxy variables.
    with OpenAI(
        base_url=url + "/v1",
        api_key=key,
        max_retries=0,
        http_client=httpx.Client(trust_env=False, timeout=150, follow_redirects=False),
    ) as client:
        llm._chat_complete_create = client.chat.completions.create
        bot = FnCallAgent(
            llm=llm,
            system_message=system,
            function_list=[LocalTool(schema, dispatch) for schema in schemas],
        )
        # A numeric guess is an exact game command. Only the local referee
        # knows the answer. Show its verdict verbatim, even if the LLM would guess.
        match = re.fullmatch(
            r"\s*(?:(?:我)?(?:猜|选|试试|猜是|猜一下)\s*[:：]?)?\s*(\d{1,4})\s*[?？。！!]?\s*",
            messages[-1]["content"],
        )
        if "guess" in bot.function_map and match:
            verdict = bot.function_map["guess"].call({"number": int(match[1])})
            emit("text", verdict)
            return verdict
        # Qwen-Agent yields cumulative message snapshots. Forward each new text span once.
        shown = {}
        last = []
        try:
            for snapshot in bot.run(messages=messages):
                # Stop only once dispatch has validated a decision. A function
                # name in the token stream alone cannot advance the world.
                if decision_ready and decision_ready():
                    return ""
                last = snapshot
                for index, message in enumerate(snapshot):
                    if message["role"] != "assistant" or message.get("function_call"):
                        continue
                    text = message.get("content") or ""
                    previous = shown.get(index, "")
                    if text and text != previous:
                        emit("text", text[len(previous) :])
                        shown[index] = text
        except ModelServiceError as error:
            raise RuntimeError("Qwen-Agent 请求本机模型失败，请尝试新对话。") from error
    if (
        not shown
        or not last
        or last[-1]["role"] != "assistant"
        or last[-1].get("function_call")
    ):
        raise RuntimeError("Qwen-Agent 未取得最终回答，请缩短问题后重试。")
    return "\n".join(shown.values()).strip()
