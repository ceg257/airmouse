# P01 星际打捞实机诊断版

用来排查“食指点了五次，只响应了一次”。同一条手环数据同时供鼠标推理和本地记录使用。游戏会记录浏览器实际收到的按键、命中对象和操作结果。**本版会真实移动和点击鼠标**，请先关闭可能误操作的窗口，并让佩戴者知晓会保存肌电、IMU 和游戏操作。

## PinchDirect 新版部署

在 GitHub 打开 [P01-PinchDirect.tar.gz](https://github.com/ceg257/airmouse/blob/experiment/airmouse-1214/packages/P01-PinchDirect.tar.gz)，点 **Download raw file**，传到鲁班猫主目录。使用原有 Python 环境、桌面与校准文件。先停旧 4 号和 6 号，保留 2 号。无需安装下面的旧包。

**4 号窗口**首次解压并检查。确认输出包含 `pinch_direct` 和 `pinch_guard` 为 true 和 `stride_ms` 为 48。

```bash
mkdir -p ~/p01-direct
tar -xzf ~/P01-PinchDirect.tar.gz -C ~/p01-direct
cd ~/p01-direct/diagnostic
bash run-p01-recall.sh --pinch-mode combined --check
bash run-diagnostic.sh recall
```

**5 号窗口**照常向 127.0.0.1:9001 推流，只运行一份。放松两秒，确认光标能动。

**6 号窗口**启动包内游戏。

```bash
cd ~/p01-direct/diagnostic
bash run-diagnostic.sh game
```

**本版变化**。无需等到出现点击候选才确认捏合。拖拽时，主窗口捏合分数连续两帧达到 0.90 即可松开。另一条路径要求历史参考连续五帧达到 0.90、同期主窗口峰值至少 0.30。普通或滚轮模式的历史参考路径更严格，要求连续六帧，主窗口峰值至少 0.75。原有确认和点击补救仍保留。一次捏合后，两路捏合分数连续两帧低于 0.40 才重新允许普通点击和下一次捏合。实际操作时请松开手指，再做下一次动作。

**重点复测**。先拖住目标连续移动 8 秒，确认不会自动松开，再短捏一次释放。重复 5 轮，并测试普通模式下的单双击。日志中的 `pinch_direct` 表示历史参考独立确认，`pinch_primary_release` 表示主窗口快速释放。若提前松开或长时间不能再点击，请记录对应时间，必要时换回 [PinchGuard](https://github.com/ceg257/airmouse/blob/experiment/airmouse-1214/packages/P01-PinchGuard.tar.gz)。

**操作约定**。普通模式下单击、双击正常发送。短捏一次切到滚轮，再捏一次可退出。滚轮中食指单击或双击均只按下一次左键开始拖拽，不发送桌面双击。拖拽中捏合松开，普通点击不占释放冷却。安全超时、断流释放仍有效。以上新规则只对 P01 的 recall + combined 生效。

**没有键盘时**先做 5 轮捏合进出滚轮。再做 5 轮捏合进滚轮、食指单击拖拽、保持约 3 秒、捏合松开，换食指双击再测 5 轮。最后在普通模式测单击和双击。组间停 5 秒，记下异常的大概时间。若发生意外拖动，先停止操作并退出 4 号。

**导出**。关游戏，先在 6 号再到 4 号按 Ctrl+C，等程序退出后运行以下命令，私下发回压缩包。

```bash
cd ~/p01-direct/diagnostic
bash run-diagnostic.sh export
```

**诊断**。预期日志有 `scroll_to_drag.count`（1 或 2）、`drag_up.reason` 和 `pinch_rescue`（触发补救时）。当历史参考连续 3 个评分帧给出至少 0.90 的捏合分数，且同期窗口分数最高至少 0.50，在随后 600 ms 内遇到点击候选时优先捏合。评分间隔超过 85 ms、模式变化或失效会清除相关证据。720 ms 冷却期间不积累补救证据。上述数值是试用参数，需留意真双击被拦和拖拽提前松开。回退使用下方原 Stable48 包。

## 旧版 Stable48 实机复测

收到单独的 `P01-stable48.tar.gz` 时，请用下面的命令安装到新目录，跳过第一节中的旧包下载和解压。保留原有 Python 环境、光标校准文件和桌面设置。后面各终端的目录统一换为 `~/p01-stable48/diagnostic`。

```bash
mkdir -p ~/p01-stable48
tar -xzf ~/P01-stable48.tar.gz -C ~/p01-stable48
cd ~/p01-stable48/diagnostic
bash run-p01-recall.sh --check
```

检查输出应有 `stride_ms` 为 48、`catch_up_ms` 为 24。按第二节启动，仍用 recall。没有键盘时跳过数字标记，在游戏启动后先做 10 次单击，停 5 秒，再做 10 组双击，记下各组大概时间。测试一次滚轮保持和拖动释放。只能按组核查，无法精确判定每次意图。停掉游戏和模型后再 export。

每个 24 ms 包都会更新特征。推理默认每两包一次，确认次数不变，连续确认所需时间会相应增加。冷却仍按数据包计时。等待超过或等于 24 ms 时先更新特征，120 ms 过期保护保留。拖拽或滚轮期间连续 300 ms 没有新有效评分会安全退出相关操作。流中断、设备跳包、队列溢出仍可重置。

查看 summary.json 的 stages。warmup 是预热，连续无断流通常只有开头 47 帧。stride 为计划跳过，catch_up 为追赶积压，scored 为有效评分，expired 为网络结束时失效。network_ms_p50_p95_max 只统计真正运行网络的耗时。检查 resets、inference_stall、proposal_blocked 和 dropped。单次候选增加不代表准确率提高。

## 一、第一次安装

在 GitHub 打开 [诊断包](https://github.com/ceg257/airmouse/blob/experiment/airmouse-1214/packages/P01-SpaceSalvage-live.tar.gz)，点 **Download raw file**。只需把这个文件传到鲁班猫当前用户的主目录。请用已有的 P01 演示环境，游戏和推理都在这台板子上运行。

- 依赖原有 Python 环境（含 NumPy、SciPy、PyTorch）、X11 桌面、XTest、xdotool 和浏览器。保留原机的 `~/airmouse/cursor/cursor_v3.py` 和 `calib_v3.json`。包里没有个人校准文件。
- 以下命令按同一用户、桌面 `:0` 编写。先退出旧 4 号鼠标和旧 6 号游戏服务，保留 2 号手环连接。首次解压请使用空目录，避免混入旧文件。

```bash
mkdir -p ~/p01-live
tar -xzf ~/P01-SpaceSalvage-live.tar.gz -C ~/p01-live
cd ~/p01-live/diagnostic
bash run-p01-recall.sh --check
```

检查报错先解决环境或文件缺失。通过只说明程序自检成功，尚未测试手环和真实点击。

## 二、每轮测试按 4 → 5 → 6 启动

**4 号窗口，启动鼠标并录制**。保持这个窗口运行。

```bash
cd ~/p01-live/diagnostic
bash run-diagnostic.sh recall
```

**5 号窗口，沿用原推流命令**。看到 4 号的 `trial_started` 后，启动原来的 `rk_stream`，目标为 `127.0.0.1:9001`。如果已在向这里推流，保持一份即可。手放松约两秒，确认光标能动。无需再开 Windows 采集。

**6 号窗口，打开游戏**。在同一块板子上执行。

```bash
cd ~/p01-live/diagnostic
bash run-diagnostic.sh game
```

没有自动打开时，在板端浏览器打开 6 号打印的完整 `http://127.0.0.1:端口/` 地址。直接双击 HTML 无法记录。先确认处于普通移动模式。捏合切换滚轮，滚轮中食指单击进入拖拽，再捏合释放。**测试单击前先退出滚轮、拖拽和冻结**。

**开局检查**。先在游戏内用食指试点一次，旁观者同步按主键盘 1，在另一个终端进入 `~/p01-live/diagnostic` 后运行 `bash run-diagnostic.sh report`。检查 packet、inference、ready 和 mark 均有计数。第一条是试点，和正式两组分开看。录制中尚无结束记录，提示 still running 属正常。缺 ready 先查游戏，缺 packet 或 inference 先查推流和模型。

## 三、两人配合测一轮

佩戴者操作空鼠，旁观者在**动作刚开始时**按主键盘上排数字。保持游戏页面有焦点。每个意图只按一下，没看到响应也要标，别等游戏反馈再按。数字只用于记录。

| 按键 | 佩戴者想做什么 |
| --- | --- |
| 1 | 食指单击 |
| 2 | 食指双击，整组只按一次 2 |
| 3 | 中指右键 |
| 4 | 捏合 |
| 5 | 无名指离合 |

1. 先选画布空白处，单击 5 次，间隔约 2 秒。再单击 5 次，间隔约 1 秒。旁观者一共按 10 次 1。空白处没有任务效果也正常。
2. 停几秒，再对准箱子做双击，右键切换热成像。随后正常玩，扫描卫星、搬运核心。留一小段只移动不主动点击的时间，方便查误触，记下这段时间。
3. 没人标记时也能查模型输出和游戏响应，但无法知道完全漏掉了几次。测试中尽量别混用普通鼠标。

## 四、结束和发回

先关游戏页面，在 6 号按 Ctrl+C 停服务，再在 4 号按 Ctrl+C，等程序退出。按原流程停止 5 号推流。**在启动下一轮之前**执行下方命令。

```bash
cd ~/p01-live/diagnostic
bash run-diagnostic.sh export
```

最后一行 `Private recording` 后面是要私下发回的压缩包路径。请一并写明佩戴者代号、版本、异常发生的大概时间。**不要上传原始日志到 GitHub**。每轮单独存放在 `~/airmouse-recordings/`，`current.txt` 指向最近一轮。补导出旧轮时，在 export 后加该次目录完整路径。

## 五、遇到问题先看这里

| 现象 | 处理 |
| --- | --- |
| 游戏一直等待或光标不动 | 先查 2 号连接、5 号目标端口和 4 号是否持续收到数据，确认没有旧程序占用端口 |
| 没有 game.jsonl 或没有 ready | 检查用的是包内游戏和 6 号打印的网址。每次重启模型都要重启游戏服务，否则仍在写上一轮 |
| attempts.csv 只有表头 | 确认焦点在游戏内，用主键盘数字，检查 game.jsonl 是否有 mark |
| 录制不完整或 dropped 非零 | 留下这一轮并注明异常，查磁盘空间和板端负载。等 4 号正常退出后再导出 |
| 想比较旧版本 | 只把 4 号命令末尾 recall 换成 fixed（固定 720 ms）或 dynamic（动态冷却）。分开录制，其余条件保持相同 |

## 六、分析者怎么读

只生成报告用 `bash run-diagnostic.sh report`。导出时也会自动生成。

- `summary.json` 查看 events 中的 packet、inference、ready、mark，及排队、推理时间和重置次数。dropped 为 0 只代表记录队列未丢记录，不能排除上游断流。
- `attempts.csv` 每个数字标记一行。依次看单击和双击峰值、gesture 判决、dispatch 发送尝试、browser_down 浏览器按下（0 左键，2 右键）、game_effect 游戏结果和 warnings。发送尝试不能保证实际送达。按标记前 150 ms 到后 1500 ms 初步匹配，遇到下一标记提前 150 ms 截止，连续点击请复核时间线。
- `timeline.csv` 按板端时间合并事件。查 down 的 field 是否在画布内，aim 是否命中目标，ignored 是否移动超过 55 或冻结，unlock 是否释放核心，recycled 是否回收成功。普通鼠标也会产生 down。
- `session.jsonl` 保存原始包和推理过程。packet 按时间×通道存放，kind 16 为九路 EMG，17 为六路 IMU。device_ms 是设备时间，unix_ms 是系统时间。scores 按背景、单击、双击、中指、捏合、离合排列。高召回版两行分别对应原始参考和历史参考。`game.jsonl` 保存游戏事件和人工标记。

开发者使用 Python 3.10 或更新版本，在仓库根目录运行 `bash tools/build_live_bundle.sh` 可重建包，需本地有主分支提交 29d2a6a，或把原版 SpaceSalvage-lite.zip 的路径作为第一个参数传入。原版游戏保留在 main。
