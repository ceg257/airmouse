# infer/ · MLP 推理与训练

共享特征：600 ms 窗（300 样本）、6 段 × 9 通道，每段每通道 `log1p(RMS)` + `log1p(mean|diff|)` = 108 维；
仅 EMG（IMU 未接入）。模型：108→32→16→6 MLP。

## 回放（不驱动鼠标）

```powershell
python infer/infer_realtime.py --model models/mlp_v3_20261207_v1/model.npz   --config models/mlp_v3_20261207_v1/config.json   --replay "<录制目录>" --mouse dry
```

会打印每个触发事件，以及 `[mouse/dry]` 映射结果（左右键为点击脉冲，pinch/clutch 仅提示）。

## 实时 TCP

```powershell
python infer/infer_realtime.py --model ... --config ... --tcp 0.0.0.0:9001 --mouse xdotool
```

板端用 `rk_stream` 连入；帧格式见 `rk_protocol.py`。`--mouse xdotool` 只在 Linux/板端有效。

## 双击仲裁原型

[`left_click_arbiter.py`](left_click_arbiter.py) 接收首击候选和双击确认，返回一次单击或一组双击的请求。普通首击到期后补一次单击，只有早期候选的动作到期后结束。从仓库根目录可以运行以下验证。

```sh
python -m unittest discover -s tests -p test_left_click_arbiter.py -v
```

当前原型可单独运行离线测试。板端双击仍需把连续波形打分和 X11 输出接到实时入口。调用方为同一动作分配相同的 `episode`，使用主机单调毫秒时钟，并以 `next_deadline` 唤醒定时处理。同一时间到达的模型事件先于超时处理。断流、重连或冻结时清空待决，并由实时入口丢弃旧连接的回调。

板端验收需记录实际发送的两次按下与松开、间隔和光标位置。既有干跑里曾出现同一试次被分成两个 `episode` 并各发送一组双击的情况，接入时也要验证动作归属和去重。

## 训练 / 评估

```powershell
python infer/train.py --data "<数据集>" --out runs/exp1 --splits "<splits.json>"   --config infer/config_v3_reset.json --allow-mixed-subjects
python infer/evaluate.py --run runs/exp1 --data "<数据集>" --config infer/config_v3_reset.json
```

标签规则、C 解码参数、数据契约见 `docs/architecture.md`；数据不随仓库分发。
