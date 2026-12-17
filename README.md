# AirMouse

**P01 捏合与拖拽修复版** · [下载 PinchDirect（含星际打捞）](packages/P01-PinchDirect.tar.gz) · [安装和复测](docs/live.md) · [回退 PinchGuard](packages/P01-PinchGuard.tar.gz) · [回退 Stable48](packages/P01-stable48.tar.gz) · [原诊断包](packages/P01-SpaceSalvage-live.tar.gz)

打开新版文件后点 Download raw file。新版沿用 48 ms 调度，在组合模式下用两路证据保护捏合。滚轮中食指单击或双击都能开始拖拽。用 `bash run-diagnostic.sh recall` 启动。

实验分支使用 [板端滚轮、状态和评估说明](docs/experiment_1214.md)、[单双击补采](collect/01_单双击补采.md) 和 [多用户采集](collect/02_多用户采集.md)。原始演示版固定在 f4c63ec。

肌电（9 通道 EMG @500 Hz）+ IMU（6 通道 @200 Hz）腕带式空鼠。本仓库包含：**波形采集工具、MLP/TCN 推理与训练代码、固定模型版本、历史部署快照和文档**。

## 仓库结构

| 目录 | 内容 |
|---|---|
| `collect/` | Windows 采集工具（PySide6 + pyqtgraph）：实时波形、引导采集、回放修订、按键打点、棋盘推流连接 |
| `infer/` | MLP 推理/训练核心：特征、引导标签、C 解码、实时推理（回放/TCP）、训练与评估脚本、配置 |
| `models/` | 固定模型版本（含模型、配置、指标、数据来源、manifest）；代码同仓库当前状态 |
| `releases/` | 冻结尾部的历史部署快照（`20261205` MLP、`20261208-tcn-shadow` TCN），内部路径自包含 |
| `docs/` | 架构、采集协议、手势映射、模型训练/发布说明、数据集检查 |
| `tests/` | 离线测试：鼠标点击语义、模型版本完整性 |

数据、录制和实验产物**不进仓库**。

## 当前模型状态

| 版本 | 类型 | 指标（口径） | 出处 |
|---|---|---|---|
| `models/mlp_v3_20261207_v1` | MLP (108→32→16→6) | 三折同批留出 423/480 = 88.1%（误触 128/h）；3 个留出组 52/60 | `models/.../metrics.json` |
| `releases/20261208-tcn-shadow` | TCN + 长手势头 | 三折同批留出 445 命中 + 19 未匹配 = 464（原包未说明 16 个动作）；同口径基线 444 | `releases/.../release.json` |
| `releases/20261205` | 旧 MLP（C 解码） | v3 同批上 274/480 = 57.1% | `docs/model_mlp_v3_training.md` |

**这些数字不能说明什么**：
- 都是**同批跨佩戴离线回放**（同一受试者、同一晚/同一批佩戴留出），不是跨天/跨人结论；
- TCN 的 445 与基线 444 只差 1 个动作，属噪声级，不能写成“TCN 优于基线”；
- TCN 是 shadow 回放候选，**未上板**；C 解码 refractory=1.2s 会挡住双击/连点；
- 背景误触样本很小（约 125 秒/折），误触率只能当量级参考。

四类目标：`index_click`（食指点击）、`middle_click`（中指动作，映射待定）、`pinch`（拇指+食指捏合）、`clutch_thumb_ring`（拇指+无名指捏合）。

## 快速开始

### 1) 采集（Windows）

```powershell
cd collect
python -m venv .venv-wave
.\.venv-wave\Scripts\python -m pip install -r requirements-wave.txt
.\.venv-wave\Scripts\python studio_qt.py --demo
```

真实设备去掉 `--demo`；采集界面监听本机 `127.0.0.1:9002`，板端推流见 `collect/README.md`。

### 2) 推理回放（离线验证，不驱动鼠标）

```powershell
python infer/infer_realtime.py `
  --model models/mlp_v3_20261207_v1/model.npz `
  --config models/mlp_v3_20261207_v1/config.json `
  --replay "<录制目录（含 emg.csv）>" --mouse dry
```

### 3) TCN shadow 回放（可选，需 PyTorch）

```powershell
cd releases/20261208-tcn-shadow
python -m pip install -r requirements.txt
python replay.py --check
python replay.py --replay "<录制目录>" --fold f1
```

### 4) 训练（需要本地数据集，仓库不含）

```powershell
python infer/train.py --data "<数据集目录>" --out runs/exp1 `
  --splits "<splits.json>" --config infer/config_v3_reset.json --allow-mixed-subjects
```

训练/评估细节见 `docs/model_mlp_v3_training.md`。


## 板端试用（F1 环境）

**[两种方案的试用步骤和测试清单](docs/pinch_trial.md)**。方案一在启动时选滚轮或拖拽，方案二在使用中切换。普通状态下都支持食指单击和双击。保留板端腕带推流，每次只运行一个入口，Ctrl+C 退出。

```bash
# 方案一 · 选滚轮
bash run-scroll.sh --check
bash run-scroll.sh --click 2>&1 | tee scroll.log

# 方案一 · 选拖拽
bash run-drag.sh --check
bash run-drag.sh --click 2>&1 | tee drag.log

# 方案二 · 短捏进滚轮，食指单击转拖拽，再短捏释放
bash run-combined.sh --check
bash run-combined.sh --click 2>&1 | tee combined.log
```

去掉 `--click` 只移动光标并记录按钮请求。旧入口 `run-double-click.sh` 默认使用滚轮版。打包可运行 `bash tools/build_double_click_trial_bundle.sh`，文件在 dist/。

## 部署要点（旧 MLP 入口 infer/infer_realtime.py）

- 板端推流帧：8 字节头 + 225 字节 payload（`infer/rk_protocol.py`）；
- 推理进程只消费 notch 后的 9 路 EMG（IMU 尚未接入光标）；
- 鼠标输出：**一次确认事件 = 一次完整 click（mousedown→60ms→mouseup）**，并记录光标位置；
  目前只接了左/右键（xdotool），pinch 滚轮/离合、IMU 光标**未实现**；
- 断线/退出会调用 `release_all()` 释放按键，但板端注入仍需现场验证；
- C 解码 `refractory=1.2s`，会挡住 1.2s 内的紧邻操作（双击/连点受限）。

## 文档

- `docs/architecture.md`：全链路（采集 → 特征 → 标签 → 解码 → 部署）
- `docs/collect_protocol.md`：采集协议（佩戴组、试次、干扰、静音、质量检查）
- `docs/gesture_mapping_v1.md` / `gesture_mapping_v2.md`：手势规则与鼠标功能语义映射（含待拍板问题）
- `docs/model_mlp_v3_training.md` / `model_mlp_v3_release.md`：v3 数据挑选、训练、多维检查与固定版本
- `docs/dataset_qc_v2v3.md`：新数据集检查与旧模型实测
- `docs/deploy_mlp_c.md`：C 解码部署说明（历史）
- `releases/README.md`：发布快照索引、TCN 口径与校验说明

## 数据与发布规则

- 录制数据、`数据集*`、`runs/`、日志、虚拟环境**不进仓库**（见 `.gitignore`）；
- `models/` 是当前固定模型；`releases/` 是冻结快照，**不要手改包内文件**（会破坏 manifest 校验）；
- 包内说明若与当前实现冲突，以包内说明为准并另开新版本，不要原地修改。

## 测试

```powershell
python tests/test_mouse_click.py        # 点击脉冲成对、光标记录
python tests/test_model_integrity.py    # 模型/配置/manifest 完整性
```

## 目录迁移说明

旧仓库结构（根目录平铺采集代码 + `deploy/`）→ 新结构见 `MIGRATION.md`；历史部署快照保留在 `releases/`，未删除任何旧文件。
