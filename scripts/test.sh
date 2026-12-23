#!/bin/bash
set -eu
cd "$(dirname "$0")/../qwen_agent"
exec /usr/bin/python3 -E -s -m unittest check_world check_home check_spatial check_recall
