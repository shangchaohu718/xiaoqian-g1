#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")/.."
uv pip install --python /usr/bin/python3 --only-binary :all: --target .runtime/qwen_agent/framework --index-url https://pypi.org/simple 'qwen-agent==0.0.34' 'soundfile==0.13.1' 'tqdm==4.67.1' 'openai==3.71.0' 'httpx==0.29.0'
