#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$dir"
launcher="$dir/xiaoqian-walk-world.desktop"
cat > "$launcher" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=小千 · G1 步行版 常驻世界
Comment=与本地 G1 交互，规划步行路线与观察目标
Exec="$PWD/world.sh"
Icon=$PWD/xiaoqian.svg
Terminal=false
Categories=Utility;
Keywords=Qwen;小千;G1;Walk;MuJoCo;
StartupNotify=false
EOF
desktop-file-validate "$launcher"
update-desktop-database "$dir"
shortcut="$(xdg-user-dir DESKTOP)/小千 G1 步行版 世界.desktop"
if [[ ! -e "$shortcut" ]] || cmp -s "$launcher" "$shortcut"; then
    install -m755 "$launcher" "$shortcut"
    gio set "$shortcut" metadata::trusted true
fi
