"""Local Qwen4 harness. Only explicit, bounded functions can run on the host."""

from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
LOCAL = build_opener(ProxyHandler({}))


def tool(name, description, **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in fields.items()},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }
