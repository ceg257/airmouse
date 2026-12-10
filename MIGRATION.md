# 目录迁移说明（2026-12-10）

| 旧路径 | 新路径 | 说明 |
|---|---|---|
| 根目录 `studio_qt.py` 等采集代码 | `collect/` | 采集工具整体移入；同步了简化协议（删除 background、干扰 8 种各 3 次） |
| 根目录 `README.md` | `collect/README.md` | 原采集工具说明保留；仓库根新增总览 README |
| `deploy/20261205/` | `releases/20261205/` | 历史 MLP 部署快照，内容与内部相对路径不变 |
| `deploy/20261208-tcn-shadow/` | `releases/20261208-tcn-shadow/` | TCN shadow 回放候选，manifest/权重路径均为相对路径，移动后不变 |
| （新增） | `infer/` | MLP 推理/训练核心，来自本地 `手势识别MLP/` 当前版本 |
| （新增） | `models/mlp_v3_20261207_v1/` | 固定模型版本（模型+配置+指标+来源+manifest） |
| （新增） | `docs/` | 架构/协议/映射/模型说明 |
| （新增） | `tests/` | 离线测试 |

未提交：录制数据、`数据集*`、`runs/`、日志、虚拟环境（见 `.gitignore`）。

旧路径引用如需更新：外部脚本里的 `deploy/20261205/...` 改为 `releases/20261205/...`；
采集工具启动命令从 `python studio_qt.py` 改为 `cd collect; python studio_qt.py`。

## 需要人工注意：采集工具的默认目录跟着脚本走

`studio_qt.py` 用 `ROOT = Path(__file__).parent` 决定默认录制目录、`studio_config.json`、日志位置。
迁移后这些默认路径变成 `collect/recordings/`、`collect/studio_config.json`。

- 旧录制文件不会自动搬过去：请手动把原 `recordings/` 移到 `collect/recordings/`，或在界面「设置」里改保存目录；
- 受试者编号等设置存在 `studio_config.json`，需要时把旧文件复制到 `collect/`；
- `recordings/`、`studio_config.json` 仍被 `.gitignore` 忽略，不会误提交。
