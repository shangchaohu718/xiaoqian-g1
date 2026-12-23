# 小千 G1 步行版交接说明

## 从一个新检出开始

在仓库根目录运行 `./install.sh --launch`。脚本只在缺少系统包时使用 APT，找不到 uv 时会校验并解包项目私有的 uv。它会准备两个独立的 Python 3.11 环境，依次检查步行、雷达、地图重定位和图库检索。无需 Qwen 或 PERA。只想安装和验证时去掉 `--launch`。

桌面进程用系统 Python 和 PyQt5。物理进程使用 `.venv` 和 [walk.lock](scripts/walk.lock) 中的 CPU 版 PyTorch、MuJoCo 等依赖。`scripts/fetch_walk.py` 从 [Unitree RL Gym 固定版本](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) 获取 G1 12 自由度模型、网格和单个步行策略，约 25 MiB。按 `scripts/unitree.sha256` 校验后缓存在 `.runtime/unitree`。参见 [Unitree 许可及署名](docs/UNITREE-LICENSE.md)。

`world_body.sh` 默认用 EGL，驱动不兼容时可在桌面会话试 `MUJOCO_GL=glfw ./qwen_agent/world.sh --home`。

`./qwen_agent/world.sh` 进入平地世界。`./qwen_agent/install-home.sh` 和 `install-world.sh` 可选，用于安装桌面入口，需系统安装 desktop-file-utils、xdg-user-dirs 和 gio。桌面启动不会自动继承临时终端变量，首次排错请直接在同一终端启动。

## 模块边界

| 入口 | 行为和约束 |
| --- | --- |
| `world.py`、`world_server.py` | Qt 主进程发送 JSON 操作，物理进程独占 MuJoCo 状态。两个视角经共享内存返回。执行结果以仿真事件为准。 |
| `world_body.py` | 从本地加载 Unitree TorchScript，47 维观测、12 维腿部动作。物理步长 2 ms，每 10 步更新控制。零命令期间用短程位姿反馈抑制原地踏步漂移。失衡锁定后手动重置。 |
| `world_plan.py`、`home_plan.py`、`home_layout.py` | 固定户型导航使用仿真位姿和 A*。短指令直接执行。增加动作时检查动作白名单、指令解析和物理执行器三处。 |
| `world_eye.py`、`home_memory.py` | 头部 RGB-D 通过颜色和深度识别场景里的指定物品。固定家具名称关联已知区域，历史记录仅作线索。 |
| `world_radar.py`、`radar_nav.py`、`radar_slam.py`、`radar_restore.py` | 另一条独立路线使用模拟测距、ICP、DimOS 前沿、栅格寻路和多次点云复核。恢复任务仅按地图编号和帧序号寻址。 |
| `visual_memory.py`、`vision_index.py` | 原生图库和单独的视觉进程。按地图隔离 Chroma，使用 CLIP 排序。选中照片只定义历史站位和朝向。 |
| `world_agent.py`、`home_loop.py`、`harness.py`、`engine.py` | 可选语言层。将模型输出限制到可执行步骤。复核按任务编号和序号匹配，拒绝失效结果。 |

## 雷达和图库

安装脚本将 [DimOS e07d291](https://github.com/dimensionalOS/dimos/tree/e07d2910bba5c47f5cabdfbb467e6be8c12ad00a) 的源码放在 `.runtime/dimos-src`，生成 LCM 消息类型并关联到 `.venv-dimos`。[dimos.lock](scripts/dimos.lock) 固定仿真所用模块的依赖，包括 Open3D、ONNX Runtime 和 ChromaDB。这里不安装实机驱动。

`scripts/fetch_clip.py` 从 DimOS 数据桶下载约 374 MiB 的 CLIP 压缩包，校验归档和 [8 个文件](scripts/clip.sha256) 后再启用。默认缓存位于 `.runtime/cache/dimos/data/102f11bb0aa952b3cebc4491c5ed3f21/models_clip/`。网络中断后重新运行 `./install.sh`，脚本会复用已校验的文件并尝试续传。若发现已有缓存损坏，先按提示备份并移走对应目录。

### 已有环境离线复用

已有公开步行资源、对应版本的 DimOS 源码环境和 CLIP 缓存时，可以跳过安装。以下变量使用绝对路径，`DIMOS_CACHE` 指向包含 `dimos/data` 的上层目录。自检和启动在同一终端执行。使用默认目录时省略三个 `export`。

```bash
export MOTION_PYTHON=/absolute/path/to/walk-env/bin/python
export DIMOS_PYTHON=/absolute/path/to/dimos-env/bin/python
export DIMOS_CACHE=/absolute/path/to/cache
./install.sh --check
./qwen_agent/world.sh --home
```

`--check` 不安装软件或拉取资源。常规安装始终使用仓库内的两个虚拟环境。若设置了自定义 `DIMOS_CACHE`，启动时也需保留该变量。

请看[图库操作说明](qwen_agent/README.md)。雷达使用 43 cm 的障碍净空门槛。有些行进中拍到的视角不适合站定转向。遇到无路或定位歧义时换一个视角。环境或雷达参数变更后请重新建图。

## 可选语言模型

`./qwen_agent/install-framework.sh` 用 uv 将 Qwen-Agent 及相关包安装到 `.runtime/qwen_agent/framework`。另行准备支持当前参数的 llama.cpp 服务程序和本地 GGUF。开发机原配置使用 Vulkan 版本 b13359、NVIDIA 显存检测和 Qwen4 MoE 参数。分片模型指定第一片即可，其他片须同目录可读。

```bash
export QWEN_GGUF=/absolute/path/to/first-shard.gguf
export LLAMA_SERVER=/absolute/path/to/llama-server
./qwen_agent/world.sh --home
```

`engine.py` 按需在回环地址启动服务，检测 GPU 0 可用显存。通用 GGUF 未必支持其中的专家卸载选项。自由口语和「自主执行 去书房，然后回起点」会请求模型。普通「去书房」无需启动模型。未配置语言环境时请用按钮和短指令。

## 验收与维护

- `scripts/test.sh` 检查房间路线、指令白名单、记忆和图库边界。`check_walk.py` 用真实物理测试前进、转向和短时位置保持。
- `check_radar.py` 测试雷达探索和定位，`check_memory.py` 在临时目录中验证地图存取、重定位、CLIP 建库和检索。
- 更长的整屋测试需单独运行 `./qwen_agent/world_body.sh "$PWD/qwen_agent/check_radar_physics.py"`。会新建本地档案，检查三房间探索、返航、重置、重定位、远处可停靠拍摄点和首帧返回。开发机一次步行版测试观测到 55.3 平方米、46,768 个点，返航距起点约 6.2 cm。结果受机器调度、移动物品和观测影响。
- `.runtime/qwen_agent/` 下保留进程日志、室内记忆和地图。主窗口异常先看 `pickup-body.log`，视觉异常看 `vision.log`。重置世界不会删除本地地图。备份地图时应先退出程序，按整个地图目录复制，勿仅复制点云。
- 保持 `.runtime`、环境、缓存、权重、地图和个人配置在仓库外或忽略范围内。发布前检查 `git diff --cached --stat` 和 `git ls-files`。如需更新公开步行资源，须同步核对上游版本、控制器参数、关节顺序、许可和 `scripts/unitree.sha256`。
- 本项目仅用于仿真。没有实机部署、任意物品识别、全局位姿图优化或摔倒恢复。公开版未包含私有训练工程或策略。第三方组件按各自许可使用。
