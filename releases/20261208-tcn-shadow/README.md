# v3 TCN＋长手势检测回放候选

用于回放验证 9 路、500 Hz 的 v3 肌电识别。记录预测事件及其分数，适合先检查跨佩戴召回和误触。

## 运行

使用 Python 3.12 和 CPU PyTorch。

```powershell
python -m pip install -r requirements.txt
python replay.py --check
python replay.py --replay "D:\录制目录" --fold f1
```

录制目录应包含 Wave Studio 导出的 `emg.csv`。回放将动作类别、触发时间和分数写到标准输出。用 `--fold` 选择对应的交叉验证折，评估自有录制时需要按原留出划分选择。

## 板端实时演示

在已有空鼠环境上，从本目录运行 `f1_live_click_cursor.py`。脚本沿用板端 `~/airmouse/cursor/` 中的 `cursor_v3.py`、`cursor_rt.py` 和 `calib_v3.json`。协议模块可从仓库的 `infer/rk_protocol.py` 或板端已有的 `~/airmouse/deploy/20261205/code/rk_protocol.py` 加载。桌面输出用到 X11、XTest 和 `xdotool`。启动后，IMU／EMG 推流仍连接到板端 `127.0.0.1:9001`。

```bash
python3 f1_live_click_cursor.py --cursor --right-click --pinch-scroll --clutch
```

- 启用 `--right-click` 后，中指单次触发调用一次 `xdotool click 3`。
- 光标以 200 Hz 的 IMU 采样率积分，以默认 100 Hz 的节拍输出位移。EMG 推理和点击在独立线程处理，滚轮经 XTest 输出。
- 水平和垂直增益默认 30 和 16，角速度死区默认 2°/s，可通过 `--cursor-kx`、`--cursor-ky`、`--cursor-dz` 调整。

本机使用原 RK 二进制协议和模拟桌面输出，验证了推理阻塞时仍可输出光标位移，以及一次中指事件只发一次完整右击命令。板端不同应用中的右击表现、光标漂移和体感延迟待实测。

## 冻结口径

四路 TCN 使用过去 600 ms 的数据。三路使用 100 ms 分段，一路使用 50 ms 分段。独立长手势检测头采用固定训练标准化，参与降低长手势候选的入场阈值。原有连续帧确认和点按后的回位抑制继续生效。

同批 24 个留出佩戴、480 个动作的三折汇总为 **445 次命中、19 次未匹配**。召回率 **92.7%**，触发精确率 **95.9%**。对应原基线为 **444 次命中、19 次未匹配**。三折独立权重和验证折确定的参数见 `release.json`。

这批指标属于同批跨佩戴离线回放。下一步可用现场数据验证。现有 1.2 秒冷却限制短间隔双击。

`weights/` 保存三个留出折的模型权重。`manifest.json` 保存文件校验值。受试者波形、事件标签和会话清单应保留在本地。
