> 本目录是采集工具；仓库总览与推理/模型见 [../README.md](../README.md)。

# AirMouse Wave Studio

Windows 肌电/IMU 可视化与引导采集工具。支持九通道 EMG、六通道 IMU、实时显示、原始 CSV 保存、回放及引导采集。

## 安装运行

需要 Python（开发环境为 3.14）和系统自带 OpenSSH 客户端。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-wave.txt
.\.venv\Scripts\python studio_qt.py --demo
```

真实设备模式去掉 `--demo`。程序监听本机 127.0.0.1:9002。
开发板推流程序是 TCP 客户端；若使用 SSH 反向隧道，在另一个终端运行：

```powershell
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -R 127.0.0.1:19002:127.0.0.1:9002 USER@BOARD_IP
```

然后在开发板启动兼容的 rk_stream，目标 127.0.0.1:19002。板端 SDK/蓝牙驱动未包含在本仓库。界面设置中的采样率须与设备匹配（默认 EMG 500 Hz、IMU 200 Hz）。

## 引导采集

点击“引导采集”，修改动作列表、次数、准备/执行/放松时间。程序随机安排动作并自动保存。暂停会作废当前尝试，继续时重新准备本轮；关闭面板结束该次记录。动作名称是预期指令，尚未验证实际执行是否正确。

记录 cue_requested、cue_painted、trial_invalid、trial_complete、session_end，试次和尝试编号存于 events.csv 的 label JSON 字段。guide_ 事件不要当作普通 start/end 动作标签读取。

提示绘制回调不是屏幕实际发光时刻，也不是肌肉动作起点。使用主机单调时钟关联接收时间；BLE 缓冲和传输延迟尚未校准。timeline_s 只是单调显示时间，不能当作精确硬件同步。事件缺失结束记录或断流结束的尝试应视为不完整。

## 文件与隐私

每次记录输出 emg.csv、imu.csv、events.csv、metadata.json。原始九通道值保留；显示去直流仅影响波形。断流结束当前保存，重新连接后需新建记录。

录制数据、日志、个人配置、虚拟环境不会纳入版本控制。首次启动请在“设置与文件”中设置保存目录和受试者编号。请勿上传未经授权的受试者数据。

## 回放与标签编辑（2026-11-24）

回放已打开的记录时：

- **显示动作标签**：顶部色块条给出每个区间的类别与时间，各通道路径上画对应颜色的边界虚线，下方清单列出全部区间。
  手打标签读 `events.csv` 的 `label`/`start`/`end`。引导记录按采集模式读取已完成试次的执行相或空格起止。
- **编辑标签**：勾选“编辑标签”后可拖动色块边界或整段平移、双击清单里的类别改名、从空白处新建区间、删除选中行。
  保存时先把原 `events.csv` 备份为 `events.csv.bak_<时间戳>`，改动写入同目录的 `events.edited.csv`，**原 `events.csv` 不改**；
  再次打开该记录时优先读取 `events.edited.csv`。要撤销编辑，移走编辑文件即可回到原始事件。
- **对比窗口**：“设置与文件 → 新建对比窗口…”每次开一个独立进程，各自选择通道组与时间窗，互不影响。
  也可命令行 `python studio_qt.py --replay "<记录目录>" --compare --group 1 --span 10`（0=肌电，1=IMU）。
- **记住上次回放目录**：正常退出后再次启动会自动打开上次的记录目录；不恢复播放位置，仍从头播放。
- **定位**：回放中、暂停时、结束之后都能拖动底部的“定位”滑块，波形立即跳到该时刻并停住；
  点击标签表格任意一行，视窗会居中到该动作。定位会自动暂停回放，点“继续回放”回到流的位置（不从定位点重播）。
  定位只覆盖已经读入并保留的数据：每组通道默认最多保留 150 万样本（500 Hz 约 50 分钟），
  超出后早期数据不再可定位，滑块范围随之收窄。

已知限制：

- 每个视窗最多同时绘制 16 个标签区间，超出的只在清单中列出；短于视窗 6% 的区间不显示名称。
- 编辑后未保存就关闭窗口或切换记录**没有确认提示**，请先按 Ctrl+S。
- 多个窗口同时编辑同一记录没有冲突保护。
- 对比窗口之间没有联动暂停或同步光标。
- 定时引导的末段缺少下一次绘制事件时，回放按默认 2 秒并以总时长裁剪，需要人工复核。

## 目标手势的两种采集方式

- **空格控制**。屏幕提示当前动作。准备好以后，在动作开始时按下空格，在动作结束时松开。程序记录这一对起止，随后提示下一个动作。自行留出准备和放松时间。暂停会废弃未完成的尝试，继续后可重做。
- **定时引导（默认）**。跟随准备、执行、放松提示，默认分别为 2、2、3 秒。空格是可选的起止标记，倒计时照常推进。回放时用有效按键对细化所在的已完成试次，其余已完成试次按执行相显示。

空格控制的有效区间作为 `start` / `end` 写入 `events.csv`，同一文件含有 `space_session_start` 事件。定时引导把空格记为 `guide_key_onset` / `guide_key_offset`。其他采集模式沿用 `capture_` 前缀。两种模式均忽略长按自动重复。录制结束后可打开回放核对，点击“保存标签”才写入 `events.edited.csv`。

记录目录名改为 `<subject>_<YYYYmmdd_HHMMSS_微秒>`（subject 去掉空白和 `/ \ : * ? " < > |`，为空时退回纯时间戳）；`metadata.json` 追加 `session_name`、`capture_date`，其余字段不变。

## 验证

```powershell
.\.venv\Scripts\python test_guide_smoke.py
.\.venv\Scripts\python verify_guided_keys.py
.\.venv\Scripts\python -m unittest test_guide_space
```

`verify_guided_keys.py` 用离屏 Qt 与模拟引擎验证定时引导、空格键重复过滤、回放及主动保存、目录命名与 metadata。`test_guide_smoke.py` 覆盖提示时间记录、暂停重做、结束及样本保存。`test_guide_space.py` 覆盖空格控制、断流保护和回放边界。真实设备下的同步误差与长期稳定性仍待实测。按上述方式安装依赖后可运行。

`demo_signal.py` 提供 `--demo` 用的模拟 IMU；`wave_core.py` 的演示模式优先导入它，找不到时回退到旧版 `engine.py`。
`verify_wave_v3.py`、`shoot_wave_v3.py` 是本地验证与截图脚本，含本机路径，未纳入本仓库。
