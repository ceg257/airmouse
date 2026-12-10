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

## 训练 / 评估

```powershell
python infer/train.py --data "<数据集>" --out runs/exp1 --splits "<splits.json>"   --config infer/config_v3_reset.json --allow-mixed-subjects
python infer/evaluate.py --run runs/exp1 --data "<数据集>" --config infer/config_v3_reset.json
```

标签规则、C 解码参数、数据契约见 `docs/architecture.md`；数据不随仓库分发。
