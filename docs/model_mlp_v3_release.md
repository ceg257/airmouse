# 48 · v3 MLP 多维检查与固定版本（mlp_v3_20261207_v1）

> 2026-12-07。对象：`runs/v3_reset/all`（全量模型，48 train / 3 val / 3 test）。
> 结论：**24 项检查 22 PASS / 0 FAIL / 2 WARN**，已固定为 `versions/mlp_v3_20261207_v1`。

## 1. 检查清单

| 维度 | 检查 | 结果 |
|---|---|---|
| 完整性 | 模型文件存在 | PASS |
| 完整性 | 冻结快照 8 文件 sha 一致 | PASS |
| 完整性 | 训练配置 == `config_v3_reset` | PASS |
| 完整性 | 解码 = C（conf 0.85） | PASS |
| 完整性 | 标签使用精确区间（edited_refine=false） | PASS |
| 划分 | train/val/test 互斥 | PASS |
| 划分 | split 中 session 均存在 | PASS |
| 划分 | 测试组均来自 v3 | PASS |
| 标签 | 四类均有标签 | PASS |
| 标签 | pinch/clutch 使用键盘标注 | PASS |
| 标签 | pinch 标签含保持段（中位 1.82s） | PASS |
| 标签 | 抽样窗口含四类 | PASS |
| 评估 | 留出组 60 试次 | PASS |
| 评估 | 留出组召回 ≥0.80（52/60 = 0.867） | PASS |
| 评估 | 留出组误触 ≤400/h（253/h） | PASS |
| 评估 | 命中延迟中位 ≤1.0s（557ms） | PASS |
| 跨域 | D2 跨天 target ≥12/20（实际 9/20） | **WARN** |
| 跨域 | 旧 B 数据无灾难性遗忘（216 vs 旧 317） | **WARN** |
| 部署 | 部署包含模型与 rk_protocol | PASS |
| 部署 | 部署包 manifest 完整（11 文件） | PASS |
| 部署 | 部署入口与评估入口事件一致（24/24） | PASS |
| —— | `check_deploy.py`（v3 包） | PASS（文件齐全/清单/C 参数/模型一致） |

## 2. 结果汇总

| 口径 | 召回 | 误触 |
|---|---|---|
| 3 个留出组（60 试次） | 52/60 = **0.867** | 253/h |
| 三折 pooled（480 试次） | 423/480 = **0.881** | 128/h |
| 逐类（留出组） | index 14/15、middle 15/15、pinch 9/15、clutch 14/15 | — |
| D2 跨天 target | 9/20（WARN） | — |
| D2 holdout 负类 | — | 31/h |
| 旧 B 数据（跨批，未训练旧目标） | 216/400（WARN） | — |

## 3. 两条 WARN 的解释（不是完整性缺陷）

1. **D2 跨天 target 9/20**：v3 模型训练在 12-06 新批 + v2，未见 D2（11-30）域；C 解码偏保守。
   说明跨天泛化仍是待解问题，不能用 v3 模型替代跨天结论；
2. **旧 B 216/400 vs 旧模型 317/400**：v3 模型只在旧 B 上训练了负样本，没有旧 B 目标动作，
   "旧 B 上变差"是预期内的**域迁移**，不是灾难性遗忘（旧模型是专门在旧 B 训练的）。

## 4. 固定版本

`versions/mlp_v3_20261207_v1/`（14 文件，含 manifest）：

| 文件 | 内容 |
|---|---|
| `model.npz` | 全量模型 |
| `config.json` | C 解码 + 训练特征配置 |
| `splits_all.json` | 48/3/3 划分 |
| `data_source.json` | 数据来源、排除项、标签策略、已知 WARN |
| `metrics.json` | 事件级/三折/窗口级/D2 指标 |
| `code/` | 冻结代码快照（8 文件） |
| `README.md` | 版本说明（指标/用法/限制） |
| `manifest.json` | 14 文件 sha256 |

**部署入口**：`deploy_v3_20261207/`（模型 + `config_v3_reset.json` + 代码含 `rk_protocol.py` + manifest + README），
`check_deploy.py` 已通过（文件齐全、清单、C 参数、模型可加载）。

## 5. 使用与限制

- 识别测试：`--mouse dry`；推理配置必须显式传 `--config config_v3_reset.json`；
- 已知限制：同批测试（非跨天/跨人）、单种子、弱接触未覆盖、C 冷却 1.2s、鼠标仅左右键；
- 下一版若要作为正式 MLP v2：需要（a）跨天/新佩戴留出组，（b）≥3 种子，（c）v3 补 rest/distractor 与四类 key。
