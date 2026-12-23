#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
base="${BDX_ROOT:-$here/..}"
if [[ ! -x "${DIMOS_PYTHON:-$base/.venv-dimos/bin/python}" ]]; then
    echo "缺少 DimOS 环境，请先运行 ./install.sh" >&2
    exit 1
fi
mkdir -p "$here/../.runtime"
cd "$here/../.runtime"
unset PYTHONPATH
export LD_PRELOAD="$(c++ -print-file-name=libstdc++.so.6)${LD_PRELOAD:+:$LD_PRELOAD}"
export DIMOS_TRANSPORT=lcm LCM_DEFAULT_URL=memq:// PYTHONDONTWRITEBYTECODE=1
export XDG_CONFIG_HOME="$PWD/config" XDG_STATE_HOME="$PWD/state" XDG_CACHE_HOME="$PWD/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ANONYMIZED_TELEMETRY=False
if [[ "${1:-}" == */vision_index.py || "${1:-}" == */check_memory.py ]]; then
    export XDG_CACHE_HOME="${DIMOS_CACHE:-$base/.runtime/cache}" HF_HUB_OFFLINE=1 TERM=dumb
    export DIMOS_DATA_DIR="$XDG_CACHE_HOME/dimos/data"
fi
exec "${DIMOS_PYTHON:-$base/.venv-dimos/bin/python}" -u "$@"
