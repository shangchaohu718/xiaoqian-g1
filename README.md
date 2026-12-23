# 小千 G1 · 步行版

在本机运行的 MuJoCo 室内仿真。可以让 G1 走到书房，拖动地上的球看它跟随，或在行走中随时接管。仅限仿真。

![G1 走到书房后的桌面窗口和头部相机](docs/arrived.png)

**先读 [交接说明](HANDOFF.md)** · [建图和视觉记忆操作](qwen_agent/README.md)

| 使用方式 | 需要的组件 |
| --- | --- |
| 步行、转向、点击地面、按房间导航、预设巡检、RGB-D 观察 | MuJoCo、PyTorch、PyQt5 和公开 G1 步行策略 |
| 雷达探索、点云、历史地图重定位 | 加装 DimOS |
| 查找历史照片、返回选中视角 | 加装 DimOS、CLIP ONNX 和 Chroma |
| 自由口语规划和逐步复核 | 可选的 Qwen-Agent、本地 llama.cpp 与兼容模型 |

这里只保留步行控制。上肢固定，跌倒后请点「重置世界」。没有抓取、搬运、挥手、叠衣或自动起身能力。仓库不含模型权重，不需要 PERA。Qwen 可完全关闭。

## 快速开始

参考平台为 Ubuntu x86-64 桌面。以下命令从仓库根目录运行。先做无需模型、显卡或仿真器的检查。

```bash
sudo apt-get install python3-numpy python3-pyqt5 curl libegl1 fonts-noto-cjk
./scripts/test.sh
```

准备好 [uv](https://github.com/astral-sh/uv) 后，配置独立的物理环境。步行推理使用 CPU，实时画面需要可用的 OpenGL 渲染环境。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy==1.26.0 scipy==1.15.3 mujoco==3.11.0 pillow==11.2.1
python3 scripts/fetch_walk.py
./qwen_agent/world_body.sh "$PWD/qwen_agent/check_walk.py"
./qwen_agent/world.sh --home
```

`fetch_walk.py` 从 [Unitree RL Gym 的固定版本](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) 获取 G1 12 自由度模型、网格和单个步行策略，约 25 MiB。下载后逐文件校验 SHA-256，缓存在被 Git 忽略的 `.runtime/unitree` 下。不会下载 Qwen、PERA 或 CLIP。参见 [Unitree 许可及署名](docs/UNITREE-LICENSE.md)。

## 第一轮操作

1. 输入「去书房」，看右侧事件记录和相机。显示「已停稳」后再试「回起点」。
2. 鼠标点地面指定目标，拖动红蓝箱或绿球。点画面后用 W/S 前后、A/D 横移、Q/E 转向，Esc 中止任务。
3. 已配置 DimOS 时点「自主探索」。返航存档后，配置了 CLIP 的用户可以输入「查找沙发」。核对候选后点「返回拍摄点」。相似度仅用于排序，旧照片不会证明物品还在原处。

![历史相机画面检索](docs/gallery.png)
