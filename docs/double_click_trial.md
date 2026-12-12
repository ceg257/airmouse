# 空鼠双击试用

板端测试先看 [单选方案和组合方案操作说明](pinch_trial.md)。两版普通状态都有双击，旧入口仍默认开启滚轮配置。

试用包**只适用于已经能跑 F1 空鼠的 RK Linux 板**：沿用板上的 EMG 推流、X11 桌面、`xdotool` 和光标校准文件
`~/airmouse/cursor/calib_v3.json`，默认连接本机 `127.0.0.1:9001`。如果校准目录不同，用 `--cursor-dir` 指定。

本版是 **F1 锚定的双击判定**：F1 先给出首击候选，双击分支只读最近 336ms 的连续肌电；
同一状态机决定这次发 1 次还是 2 次左击。还没有接入 early 救回分支（后续版本再加）。

## 启动

解压后进入包目录，退出旧的 F1 鼠标入口，继续运行腕带推流。F1 的 Python 环境需要 `scipy`
（`torch` 等沿用 F1 环境）：

```bash
python3 -m pip install -r infer/requirements-double-click.txt
bash run-double-click.sh --check
bash run-double-click.sh --click | tee trial.log
```

- `--check`：只加载 F1、双击权重和依赖，然后退出；
- 省略 `--click`：不真正点鼠标，只打印候选与点击日志（光标仍随腕部移动）；
- 用其他 Python 解释器时，设置 `AIRMOUSE_PYTHON=/path/to/python3`；
- 仓库/包内已包含 `weights/spectral_svm_f1_shadow.npz`（1.5MB）。

## 试用动作

- **食指单击一次** → 等待约 0.2–0.3s 后发**一次**左击（比原版慢，这是双击判定的代价）。
- **食指快速点两次** → 判定为双击，程序把这个动作作为**一笔操作**发送，内部 `xdotool click --repeat 2 --delay 48 1`。
  用文本窗口检查是否一次选中一个词。
- 中指拇指捏合 → 右击；拇指+无名指捏合 → 冻结/恢复；拇指+食指捏合 → 滚轮模式。
- 双击发送期间会短暂停住光标输出，避免两次点击之间光标移动。

## 日志与验收

`trial.log` 里：

- `left_candidate`：F1 首击候选（anchor_s 是肌电时钟）；
- `absorbed_late_f1`：被吸收的同动作迟到 F1（正常应为 0，出现说明关联生效）；
- `left_request`：仲裁结果（`count=1` 单击 / `count=2` 双击），`requested_ms` 是主机时间；
- `click_dispatch` / `click_command_returned`：真实发送与返回时间，用来核对实际间隔。

试用时记录：普通单击误判、双击漏判、移动中双击、冻结、断流后的行为。
用文本编辑器/窗口验证：双击应一次选中一个词；单击不应被识别成双击。

## 打包给同伴

在仓库根目录执行：

`ash
bash tools/build_double_click_trial_bundle.sh
`

产物 dist/airmouse-double-click-trial-*.tar.gz 已包含 infer/ 试用代码、weights/、
eleases/20261208-tcn-shadow/ 和启动脚本；
解压后按上面的启动步骤执行即可。


## 离线回放实测（本链路，非训练集外）

用录制数据无头驱动 TrialLive（F1 + 双击权重 + 仲裁器），结果：

| 数据 | 结果 |
|---|---|
| v4 target 10 组（90 条可用双击，wear9 通道坏） | **83/90 试次拿到双击请求**（92.2%）；84 次 pair、1 次重复 pair、0 次误单击、0 次窗口外点击 |
| v3 历史单击（25 session / 125 个 index 试次） | 130 次单击、**0 次误双击**；单击等待 P50 288ms、P95 336ms（无头单线程模拟） |
| v4 负样本 0.969h | 左击 **17 次 = 17.5/h**；rest 0/h、background 0/h、distractor 34.5/h |

注意：v4 target 的 83/90 是**训练数据内**的链路回放，留出预期约 78/90。
单击等待在板端 240ms 推理批次下此前测得 P50 192ms / P95 312ms，以实际板端为准。
负样本样本只有约 1 小时，17.5/h 说明**手部移动时误点击仍是主要风险**，试用时重点记录。
## 已知限制

- 双击权重是 **F1-only 版本**：离线平衡档约 **78/90**（留出数据），
  比带 early 救回的对齐版（80–82/90）略低；本版先保证链路简单可试用。
- 单击延迟：仲裁器会等判定窗，历史单击额外等待约 **P50 192ms / P95 312ms**（240ms 推理批次模拟）。
- 双击两次点击间隔用 `--delay 48`，桌面是否识别为双击**以板端实测为准**；不同应用/桌面环境阈值可能不同。
- 背景误触仍是主要风险：未参与训练的 v4 负样本上 TCN F1 约 36/h（左击约 24/h），
  试用时请记录自然移动时的误点击。
- 光标模块沿用板上的 `cursor_v3.py`/`calib_v3.json`，不在本包里；没有这套文件时只能先做 `--check`。
- 断流/退出会清空缓存；`Ctrl+C` 退出后可用原来的 F1 启动方式恢复日常使用。
