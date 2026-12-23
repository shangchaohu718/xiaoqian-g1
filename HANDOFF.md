# 小千 G1 步行版交接说明

## 从一个新检出开始

先按 [README](README.md) 通过离线测试、步行测试，再打开室内世界。每一步都可以在没有 Qwen 和 PERA 的机器上执行。默认不要求安装 DimOS。请先验证「去书房」和「回起点」，再启用建图与语言规划，便于分层排错。

桌面进程用系统 Python 3.10 + PyQt5 5.15.6。物理进程独立运行，开发机使用 Python 3.11.13、MuJoCo 3.11.0、NumPy 1.26.0、SciPy 1.15.3、Pillow 11.2.1、PyTorch 2.9.1，推理显式选择 CPU。可设置 `MOTION_PYTHON` 指向已有环境的 Python 绝对路径。`world_body.sh` 默认用 EGL，驱动不兼容时可在桌面会话试 `MUJOCO_GL=glfw ./qwen_agent/world.sh --home`。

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

## 按需启用雷达与图库

开发机使用 [DimOS e07d291](https://github.com/dimensionalOS/dimos/tree/e07d2910bba5c47f5cabdfbb467e6be8c12ad00a) 和已配置的单独环境。需要该版本的导航、点云和空间记忆模块。另需系统 C++ 运行库及 g++。建议按该版本上游说明安装，准备好环境后执行以下检查。这里使用绝对路径，子进程会切换目录并清除 PYTHONPATH。

```bash
export DIMOS_PYTHON=/absolute/path/to/dimos-env/bin/python
export DIMOS_CACHE=/absolute/path/to/cache
./qwen_agent/radar.sh "$PWD/qwen_agent/check_radar.py"
./qwen_agent/world_body.sh "$PWD/qwen_agent/check_radar_physics.py"
```

`DIMOS_PYTHON` 默认指向仓库内 `.venv-dimos/bin/python`。开发机雷达环境用 Python 3.13.5、NumPy 2.4.4、SciPy 1.17.1、MuJoCo 3.7.1.dev902675331。图库另用 OpenCV、ONNX Runtime 1.25.0 和 ChromaDB 1.5.9。此版本记录供排错，未打包该外部环境。

图库读取 `$DIMOS_CACHE/dimos/data/102f11bb0aa952b3cebc4491c5ed3f21/models_clip/` 中的 `model.onnx`、分词器及配置文件。未指定缓存时使用项目 `.runtime/cache`。已有 DimOS 数据访问条件时，可单独运行以下命令准备该资源。此步会联网。

```bash
XDG_CACHE_HOME="$DIMOS_CACHE" "$DIMOS_PYTHON" -c 'from dimos.utils.data import get_data; print(get_data("102f11bb0aa952b3cebc4491c5ed3f21/models_clip"))'
```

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
- `check_radar_physics.py` 另需 DimOS。会新建本地档案，检查三房间探索、返航、重置、重定位、远处可停靠拍摄点和首帧返回。开发机一次步行版测试观测到 55.3 平方米、46,768 个点，返航距起点约 6.2 cm。结果受机器调度、移动物品和观测影响。
- `.runtime/qwen_agent/` 下保留进程日志、室内记忆和地图。主窗口异常先看 `pickup-body.log`，视觉异常看 `vision.log`。重置世界不会删除本地地图。备份地图时应先退出程序，按整个地图目录复制，勿仅复制点云。
- 保持 `.runtime`、环境、缓存、权重、地图和个人配置在仓库外或忽略范围内。发布前检查 `git diff --cached --stat` 和 `git ls-files`。如需更新公开步行资源，须同步核对上游版本、控制器参数、关节顺序、许可和 `scripts/unitree.sha256`。
- 本项目仅用于仿真。没有实机部署、任意物品识别、全局位姿图优化或摔倒恢复。公开版未包含私有训练工程或策略。第三方组件按各自许可使用。
