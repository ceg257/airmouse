# 空鼠实验版 12 月 14 日

稳定基线 f4c63ec，实验版单独运行。依赖和保护见 [操作说明](pinch_trial.md)。采集协议在 collect 下，两份协议单独随包附带。一个时间只启动一个鼠标程序。先去掉 --click 验证日志，光标仍会动。

~~~bash
bash run-scroll.sh --wheel slider --hud --click 2>&1 | tee volume.log
bash run-combined.sh --wheel horizontal --hud --click 2>&1 | tee table.log
bash run-combined.sh --wheel vertical --hud --click 2>&1 | tee page.log
~~~

vertical 沿用上下。slider 将右移映射为滚轮上、左移为滚轮下，用于音量加减，光标要先停在控件上。horizontal 发 X11 6/7 号水平滚轮，应用需支持。普通光标及拖动方向不变。--hud 可选，板端需 python3-tk 和 X11，右上角显示 WAIT 等待双流、MOVE 普通、SCROLL 滚轮、DRAG 拖拽、FROZEN 冻结。角标会占用小块屏幕，影响测试时去掉。状态变化同时记录为 mode。

## 日志核查

- 每条程序事件有 host_ms 和 unix_ms。inference 的 wait_ms 为收到包到主模型调用前的耗时（含预处理），compute_ms 为本批推理耗时。不要直接将设备秒数减主机时间。
- stream_reset 记录断流或包异常，pipeline_reset 标明 queue_delay、queue_overflow、emg_gap、packet_shape 或 session_change。drag_up 记录释放原因。保留原保护阈值，先用日志找根因。
- gesture 是已解码动作，decoder_cooldown 是候选受冷却拦截，同一动作可能涉及多个候选。operation_cooldown 为发送限频。pair_score、left_request 和 origin=timeout 区分判定与超时。scroll_unconfirmed_ignored 表示证据不足不启动拖拽。dispatch_failed、click_command_returned 区分点击命令异常与正常返回。日志不能单独证明识别正确或桌面成功。

## 统一评估

~~~bash
python tools/evaluate_trial.py --template trial.csv
python tools/evaluate_trial.py trial.csv > metrics.json
~~~

每个参与者、佩戴、配置单独建表。expected 填实际做出的动作，actual 填系统输出，统一用 single、double、right_click、freeze、scroll、drag 等。确认无响应填 none，缺证据留空或 unknown。desktop_success 为实际操作成功 1 或失败 0。latency_ms 从实际动作开始到程序输出，需同一时钟。独立背景一段一行，expected 写 background，只填 duration_s 与 false_triggers。不要把重试合并。逐类召回分母为已知输出含漏检，另报未知数。延迟只统计有时延的正确输出。误触率按有效背景总时长计算。

采集完成自动生成 quality.json，历史数据可执行 python collect/session_qc.py 录制目录。阈值为初筛，饱和只认 int16 端点，局部恒值检查从0.5秒起。质检检查原始标签结构，不判断用户实际手势或编辑文件的语义。
