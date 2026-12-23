#!/usr/bin/env bash
# Ubuntu x86-64. Keep both Python environments, source and assets local.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
root=$PWD
case "${1:-}" in
    ""|--launch|--check) ;;
    *) echo 'Usage: ./install.sh [--launch | --check]' >&2; exit 2 ;;
esac
[[ $# -le 1 && $(uname -sm) == 'Linux x86_64' ]] || { echo '需要 Linux x86-64 桌面环境。' >&2; exit 2; }
stage="准备"
trap 'echo "安装未完成 · $stage · 请检查上方错误并重新运行 ./install.sh" >&2' ERR
mkdir -p .runtime
exec 9>.runtime/install.lock
flock -n 9 || { echo '另一个安装进程正在运行。' >&2; exit 1; }
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV BDX_ROOT DIMOS_DATA_DIR DIMOS_DATA_CACHE
if [[ ${1:-} != --check ]]; then
    unset MOTION_PYTHON DIMOS_PYTHON
fi
export MOTION_PYTHON="${MOTION_PYTHON:-$root/.venv/bin/python}"
export DIMOS_PYTHON="${DIMOS_PYTHON:-$root/.venv-dimos/bin/python}"
export DIMOS_CACHE="${DIMOS_CACHE:-$root/.runtime/cache}"
[[ "$DIMOS_CACHE" = /* ]] || { echo 'DIMOS_CACHE 需为绝对路径。' >&2; exit 1; }
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}" UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-4}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/.runtime/uv-cache}"
export GIT_LFS_SKIP_SMUDGE=1 PYTHONDONTWRITEBYTECODE=1
rev=e07d2910bba5c47f5cabdfbb467e6be8c12ad00a
src="$root/.runtime/dimos-src"
step() { stage="$1"; printf '\n== %s ==\n' "$stage"; }

system_packages() {
    local missing=() elevate=() pkg
    for pkg in git curl ca-certificates g++ python3-numpy python3-pyqt5 libegl1 libgl1 libgomp1 fonts-noto-cjk; do
        if ! dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null | grep -qx installed; then
            missing+=("$pkg")
        fi
    done
    if (( ${#missing[@]} > 0 )); then
        echo "将使用 APT 补齐缺少的系统依赖 · ${missing[*]}"
        if (( EUID != 0 )); then elevate=(sudo); fi
        "${elevate[@]}" apt-get update
        "${elevate[@]}" apt-get install -y --no-install-recommends "${missing[@]}"
    fi
}

prepare_uv() {
    if command -v uv >/dev/null; then
        uv_bin=$(command -v uv)
        return
    fi
    uv_bin="$root/.runtime/tools/uv"
    if [[ ! -x "$uv_bin" ]]; then
        mkdir -p .runtime/tools
        local wheel=.runtime/tools/uv.whl
        curl -fL --retry 4 --proto '=https' --connect-timeout 30 -o "$wheel" \
            https://files.pythonhosted.org/packages/02/ba/91397c8802500976acb452b93decdfc5d22a903f561fa6e472697d997f86/uv-0.11.24-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
        echo "6ecdad43e870f88d3772d9d37e877259ae35ec374d51589805cdcf6196205829  $wheel" | sha256sum -c -
        /usr/bin/python3 - "$wheel" "$uv_bin" <<'PY'
from pathlib import Path
import sys, zipfile
out = Path(sys.argv[2])
with zipfile.ZipFile(sys.argv[1]) as wheel:
    [name] = [n for n in wheel.namelist() if Path(n).name == "uv"]
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(wheel.read(name))
    tmp.chmod(0o755)
    tmp.replace(out)
PY
        rm "$wheel"
    fi
}

environment() {
    local path="$1" lock="$2"
    if [[ ! -e "$path" ]]; then
        "$uv_bin" --no-config venv --python 3.11 "$path"
    fi
    if [[ ! -f "$path/pyvenv.cfg" ]] || ! "$path/bin/python" -c 'import sys; assert sys.version_info[:2] == (3,11) and sys.prefix != sys.base_prefix'; then
        echo "$path 已存在但不是可用的 Python 3.11 虚拟环境。请移走该目录后重试。" >&2
        return 1
    fi
    "$uv_bin" --no-config pip install --python "$path/bin/python" --only-binary :all: --no-deps -r "$lock"
    "$uv_bin" --no-config pip check --python "$path/bin/python"
}

dimos_source() {
    if [[ ! -e "$src" ]]; then
        git init -q "$src"
        git -C "$src" remote add origin https://github.com/dimensionalOS/dimos.git
    fi
    [[ -d "$src/.git" ]] || { echo "$src 存在但不是 DimOS 检出目录。"; return 1; }
    if ! git -C "$src" rev-parse --verify -q HEAD >/dev/null; then
        git -C "$src" fetch --depth=1 --filter=blob:none origin "$rev"
        printf '/*\n!/*/\n/dimos/\n' | git -C "$src" sparse-checkout set --no-cone --stdin
        git -C "$src" checkout -q --detach "$rev"
    fi
    if [[ $(git -C "$src" rev-parse HEAD) != "$rev" ]] || ! git -C "$src" diff --quiet HEAD -- dimos; then
        echo "DimOS 源码版本或内容已更改，请先备份并移走 $src。" >&2
        return 1
    fi
    "$DIMOS_PYTHON" "$src/dimos/messages/generate_python.py" "$src/dimos/msgs/raw"
    local site
    site=$("$DIMOS_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    printf '%s\n' "$src" > "$site/xiaoqian_dimos.pth"
}

if [[ ${1:-} != --check ]]; then
    step "1/6 · 系统依赖和 uv"
    system_packages
    prepare_uv
    step "2/6 · 步行环境与 Unitree G1 资源"
    environment .venv scripts/walk.lock
    /usr/bin/python3 scripts/fetch_walk.py
    step "3/6 · 独立的 DimOS、Chroma 和 ONNX Runtime 环境"
    environment .venv-dimos scripts/dimos.lock
    step "4/6 · DimOS 源码和消息类型"
    dimos_source
    step "5/6 · CLIP 模型与分词器"
    "$DIMOS_PYTHON" scripts/fetch_clip.py
fi

step "6/6 · 离线验收"
if [[ ! -x "$DIMOS_PYTHON" || ! -x "$MOTION_PYTHON" ]]; then
    echo '缺少运行环境。请先运行 ./install.sh 或指定已有环境的解释器。' >&2
    exit 1
fi
loaded=$("$DIMOS_PYTHON" -c 'from pathlib import Path; import dimos; print(Path(dimos.__file__).resolve().parents[1])')
if [[ $(git -C "$loaded" rev-parse HEAD) != "$rev" ]]; then
    echo "请使用 DimOS 版本 $rev" >&2
    exit 1
fi
"$DIMOS_PYTHON" scripts/fetch_clip.py --check
./scripts/test.sh
./qwen_agent/world_body.sh "$root/qwen_agent/check_walk.py"
./qwen_agent/radar.sh "$root/qwen_agent/check_radar.py"
./qwen_agent/radar.sh "$root/qwen_agent/check_memory.py"
echo '验证通过。运行 ./qwen_agent/world.sh --home，先点「自主探索」，返航后打开「视觉记忆」。'
flock -u 9
if [[ ${1:-} == --launch ]]; then exec ./qwen_agent/world.sh --home; fi
