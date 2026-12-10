# 39 · 全链路技术说明：数据 → 标签 → 特征 → 模型 → 解码 → 评估 → 推理

> 目的：一次把"每个环节是什么、参数是多少、为什么这么做、边界在哪"讲清楚，
> 供报告与讨论直接引用。所有数字可用 §10 的命令复现。

## 0. 一句话

**9 通道前臂 EMG（500 Hz）→ 600 ms 滑窗、每通道 6 个 bin 的对数 RMS/一阶差分（108 维）
→ 32-16 的 MLP（rest + 4 手势 + other）→ 迟滞解码（连续确认帧）→ 事件级召回/误触率评估；
单帧推理 0.21 ms，端到端事件延迟中位约 0.5 s。**

## 1. 数据

### 1.1 采集设备与格式

| 项 | 值 |
|---|---|
| 传感器 | 9 通道 EMG @ **500 Hz**（int16）+ 6 通道 IMU @ 200 Hz |
| 传输帧 | 8 B 头 + 225 B 载荷（EMG 12 样本/帧 + IMU 18 样本/帧） |
| 文件 | 每 session 四件套：`emg.csv`、`imu.csv`、`events.csv`、`metadata.json` |
| 目录 | `<subject>_<YYYYmmdd_HHMMSS_微秒>/` |
| 事件 | `guide_*`（引导模式，JSON 载荷）或 `capture_*`（D2 新协议） |
| 对时 | 全部事件带 `timeline_s`（秒），与 emg 的 `timeline_s` 同源 |

### 1.2 批次与 session 结构

| 批 | 日期 | 内容 | 用途 |
|---|---|---|---|
| A | 11-23 | 20 个引导 session，wear01；4 类 × 5 次/session（400 trial） | **只进训练**，从未被测试 |
| B | 11-24 | 5 个佩戴块 × 5 session（4 引导 + 1 手动块；共 25，排除 1 个坏块 session 后 24） | 留一佩戴 5 折的测试来源 |
| D2 | 11-30 | 6 轮 × 4 种 session（target / rest / distractor / background）= 24 | 第 1–5 轮 dev（可进训练）、第 6 轮 **holdout**（只测试） |

**session 类型与相位**：

| 类型 | 相位时长 | 每 session 内容 |
|---|---|---|
| target（引导） | 2 / 2 / 3 s | 4 类 × 5 次 = 20 trial |
| 手动块（A/B） | — | 静息 ~20 s + 手臂运动 ~35 s + 逐指探针(free) ~25 s |
| D2 rest | 2 / 25 / 2 s | 支撑静息、悬空瞄准各 1 次 |
| D2 distractor | 2 / 3 / 2 s | 5 种干扰动作 × 5 次 = 25 trial |
| D2 background | 2 / 120 / 3 s | 连续使用 120 s，不做目标手势 |

### 1.3 数据语义决定表（今天讨论的核心）

**原则**：能明确归因到"目标动作"的才进 4 类监督；
**语义接近目标动作但未完成**的片段（free、其他类的手指微调）一律 **unknown、不监督**；
"明确不是目标动作"的活动进 `other`；只有安静静止才进 `rest`。

| 数据 | 标签 | 映射为 | 理由 |
|---|---|---|---|
| 引导 4 类 trial | `index_click` 等 | 4 类动作 | 目标动作 |
| 引导准备相/放松相安静段 | `rest` | `rest` | 真静息 |
| 手动块第一段（静坐） | 静息 | `rest` | 真静息 |
| **手动块第二段（手臂像用空鼠一样移动）** | 原 `rest` | **`other`** | 之前被当 rest 是错误（rest 流形被撑宽，wear03 受害；报告 37） |
| **手动块 free（逐指探针）** | `free` | **unknown（不监督）** | 含 index/middle 等目标动作的近失运动，标 rest/other 都会教错（报告 35） |
| D2 rest 两种姿态 | `rest_supported/rest_aiming` | `rest` | 真静息（实测活动≈0） |
| D2 distractor：抬臂/移臂/转腕/调握姿 | `other_arm_lift` 等 4 种 | `other` | 明确非目标动作 |
| **D2 distractor：轻微调单指** | `other_finger_adjust` | **unknown（不监督）** | 单指动作，语义最接近 tap（同 free；报告 35） |
| D2 background 连续使用 | `background_use` | `other` | 最接近真实使用的负样本 |
| 未标注/边缘区 | — | 丢弃 | 不猜 |

**负样本预算**：纯负样本 session（手动块、D2 rest/distractor/background）每 session
rest、other 各封顶 **1500 窗**（`background_cap_no_action`）；引导 session 的 rest/other 按
"动作窗 × 3"截断（`rest_cap_ratio=3`）。目的：避免负样本洪水改变类先验（D2 首次并入时曾把召回打崩）。

### 1.3.1 窗口预算：×3 规则与纯负样本 CAP

窗口数不是数据量，是"600 ms 窗 / 20 ms hop"切出来的训练样本数。两条预算规则（`dataset.session_windows`）：

1. **×3 规则（引导 session）**：每个 session 内，`rest` 和 `other` **各自**最多保留
   `3 × 该 session 的动作窗数`（`rest_cap_ratio=3`）。
   - 目的：防止某个 session 的长时间静息/空档产生远多于动作的负样本，session 内类别失衡；
   - 实测：一个 B 引导 session 动作 1,187 窗、rest 891、other 684 → 上限 3,561，
     **规则并不生效**（负样本本来没超）；它只在"某个 session 负样本特别多"时才裁剪；
   - 注意：3 是经验值、没做过消融，是开放参数；它管的是**数据量**，
     最终类别平衡还有一层**损失权重**（balanced class weight，上限 6×），两者独立。
2. **纯负样本 CAP（手动块 / D2 rest、distractor、background）**：
   这些 session **动作窗 = 0**，×3 规则会算出 0 → 若直接套用会把整段负样本删光。
   所以走独立预算 `background_cap_no_action`：每个 session 的 `rest`、`other` 各封顶该值。
   - 历史默认 200000（≈不封顶）：当时纯负样本只有 B 的 5 个手动块（每块 ~3.6k 窗），影响小；
   - D2 并入后出现 15 个长时纯负样本 session（background 120 s、distractor 75 s、rest 50 s），
     不封顶 → 20 个 dev session 产出 90,190 窗（其中负样本 85k、动作才 5k）→ 召回从 0.892 掉到 0.829；
   - 因此改为**绝对 CAP=1500 窗/session**（每类各自）。注意：CAP 只约束**纯负样本 session 的贡献**
     （手动块 ≈1.3 万窗、D2 dev ≈4 万窗）；**负样本总量仍约 2:1 于动作**——
     A+B 下 rest 65,942 + other 27,347 = 93,289 对动作 43,845，其中 rest 大头来自引导 session 的静息相，
     ×3 规则不裁剪它（39 个引导 session 的 rest/动作比中位 0.87，无一超过 3×）。
     类别平衡由损失层 balanced 权重兜底（rest 权重约 0.35、上限 6×）。

**当前窗口量（固定语义后，含自动 other）**：

| 数据 | 动作窗 | rest 窗 | other 窗 |
|---|---|---|---|
| A | 22,692 | 43,632 | 9,136 |
| B | 21,153 | 22,310 | 18,211 |
| **A+B（训练主集）** | **43,845** | **65,942** | **27,347** |
| D2 dev | 5,274 | 21,403 | 18,629 |
| D2 holdout | 1,700 | 3,449 | 3,764 |

### 1.4 划分协议

- **5 折 = 留一佩戴块**：每折 test = B 的某一个佩戴块（4 引导 + 1 手动块，80 或 60 个动作）；
  train = A 全部 + 其余 4 个佩戴块；
- **val** = 两个非留出块的**引导** session（保证早停能看到动作样本；历史 bug：val 只有手动块导致早停失效）；
- **D2**：dev 轮可进训练；第 6 轮永不进训练，作为**跨天外部测试集**；
- 每个 run 训练时冻结 8 个代码文件 sha + `config_used.json`。

### 1.5 数据质量与排除

- 契约 C1：行数=metadata、事件成对、相位偏差、卡死通道、工频残余、跨佩戴增益 CV；
- 排除清单 `数据集_统一/EXCLUDED.json`：`20261124_175647_503810`（ch2 卡死 61 s），
  所有读取入口生效（曾因它进入 wear06 测试集导致假性 0.75）；
- D2 已单独质检：24/24 行数一致、0 卡死、0 饱和、0 事件/相位异常。

## 2. 标签

### 2.1 为什么自动标签

没有逐动作起止真值。旧方案用含直流的包络（`|x|`）打分，被通道 DC 偏移污染（DC 可达数千 counts），
标签随接触漂移；改为**去直流 + 通道中位**后 800/800 trial 全部可标、A/B 一致
（详见报告 33）。人工编辑文件若存在，仅取"类别 + 搜索起点"，边界仍由信号规则重算（`edited_refine`）。

### 2.2 AC 打分算法（`guided.py`）

```
1) 每通道 AC：hp(t) = x(t) − movavg(x, 500 ms)（edge padding）
   ACenv(t) = 25 ms 平滑后的 |hp(t)|
2) 每通道基线：base_c = session 内 ACenv 的中位数；下限 = 0.05 × 中位（坏通道保护）
3) 多通道分数：score(t) = median_c max(0, ACenv_c(t)/base_c − 1)
4) 搜索窗：auto 路径 [p1, p2 + 1.5 s]；edited 路径 [min(人工起点, p1), 峰值 + 尾]
   p1 = 执行相提示时刻，p2 = 放松相提示时刻
5) 峰值：peak = max(score) over [p1, p2]（只取执行相）
6) 阈值：on  = max(0.3, 0.15 × peak)
         off = max(0.2, 0.40 × peak)；pinch 专用 off = 0.30 × peak（覆盖回位峰）
7) 起点：连续 ≥ on 达 0.10 s 的第一帧
8) 终点：起点之后最后一次 ≥ off 的帧
9) 端点保护：起点 ≥ p1 − 0.2 s；tap 类终点 ≤ p2 + 0.8 s；hold 类 ≤ p2 + 1.6 s
```

**为什么用通道中位**：动作时多数通道同时抬升（比值≥2 的通道数中位 9/9、P5 8/9），
中位对 1–2 个坏通道稳健（注入坏通道后峰值偏移中位仅 8 ms）。

### 2.3 标签统计（AC 规则，A/B 一致性）

| 类 | 数量 | 时长中位 |
|---|---|---|
| index_click | 100 / 95（A/B） | 0.59 / 0.62 s |
| middle_click | 100 / 95 | 0.53 / 0.51 s |
| pinch | 100 / 95 | 2.47 / 2.50 s |
| clutch_thumb_ring | 100 / 95 | 0.73 / 0.81 s |
| A/B 长度比 | — | 1.05 / 0.96 / 1.01 / 1.10（契约 C2.5 通过） |

### 2.4 已知边界

- 标签与特征同源（都是 AC 能量类特征）→ 评估有自证风险，缺独立人工真值；
- pinch 标签长（~2.5 s）→ 类别窗口比 5.6×（契约 C3.4 WARN）；
- 端点是"最后一次超过 off"，不是真实肌电结束点；搜索窗/阈值是经验参数（报告 29/32）。

## 3. 特征

### 3.1 预处理

- 工频陷波：**49.87 Hz，Q=8，IIR**（训练与推理同一实现）；不额外带通；
- IMU 当前**不参与**特征（协议里保留，后续可用）。

### 3.2 窗口与 hop

| 项 | 训练 | 推理 |
|---|---|---|
| 窗长 | 600 ms = 300 样本 | 同 |
| hop | 20 ms = 10 样本 | 40 ms = 20 样本（`hop_ms=40`） |
| 窗口内容 | 9 通道 × 300 样本 | 同 |

### 3.3 特征公式（每通道 12 维）

```
窗内每通道去均值：u_c = x_c − mean(x_c)
6 个等宽 bin（每 bin 50 样本）；每 bin 每通道两个数：
   f1 = log1p( RMS(u_c in bin) )             # 幅度
   f2 = log1p( mean|diff(u_c in bin)| )      # 高频/粗糙度
→ 9 通道 × 6 bin × 2 = 108 维

重要：实际排布是"先 bin 后通道"（common.features 按 bin 循环）：
  dim 0–8   = bin0 的 9 通道 RMS；dim 9–17 = bin0 的 9 通道差分；
  dim 18–26 = bin1 的 9 通道 RMS；……
  通道 c 的 12 维是 {18b+c, 18b+9+c | b=0..5}，不是连续 12 维。
  （2026-12-04 更正：此前按连续 12 维做通道掩码的分析作废，见报告 43 §6。）
```

- 只保留幅度/变化量级信息，不做频域分解、不做通道间相关；
- 无逐 session 增益归一化（`session_gain=false`）——这是已知的跨佩戴弱点（报告 37）。

### 3.4 模型内标准化

推理/训练对 108 维输入做 `(feat − mean)/scale`（训练集统计量，存在模型文件里）。

## 4. 模型

| 项 | 值 |
|---|---|
| 结构 | 108 → 32 (ReLU) → 16 (ReLU) → K 类 softmax；无 dropout |
| 类别 | `rest` + `index_click` + `middle_click` + `pinch` + `clutch_thumb_ring` + `other`（`clutch_three_open` 声明但无样本，自动不出现） |
| 损失 | 交叉熵 + **balanced 类权重**（按窗口数反比，上限 6×） |
| 优化 | Adam，lr 1e-3，weight decay 1e-4 |
| 轮数 | 120 epochs，早停 patience 15（看 val_loss） |
| batch | 64 |
| 种子 | 42（单种子；结论未含多种子 CI） |
| 训练时长 | 单折 ~15–20 min（CPU/numpy） |
| 一致性 | 训练与推理用同一套 notch/窗长/特征；代码与配置训练时冻结 |

## 5. 解码（`infer_realtime.Pipeline._decode`）

每 40 ms 对最新 600 ms 窗口算一次概率，然后：

```
p = softmax(logits)；cand = argmax(p)，pc = p[cand]

# 1) other 边距（当前 other_margin=0，即关闭）
margin_ok = (other_margin<=0) or (pc − p[other] ≥ other_margin)

# 2) 迟滞状态机
若 margin 不满足：run = None
否则若 cand == run_cls 且 pc ≥ exit_min：run_len += 1      # exit_min = conf_min × exit_ratio
否则若 pc ≥ conf_min：run = (cand, 1)
否则：run = None

# 3) 触发（每次 run 只在 run_len == confirm 时触发一次）
触发条件：run_cls ∉ {rest, other} 且 run_len == confirm(run_cls) 且 t − last_fire ≥ refractory
```

| 参数 | 研究基线默认 | 部署 C（2026-12-05） | 含义 |
|---|---|---|---|
| `conf_min` | 0.70 | **0.85** | 进入一个 run 的单帧最小概率 |
| `exit_ratio` | 0.45（exit_min=0.315） | 0.45（exit_min=0.3825） | run 内允许的最低概率 |
| `confirm_frames`（默认） | 3（120ms） | 6（240ms） | 默认确认帧数 |
| per-class confirm | index/middle 4，pinch/clutch 8 | index/middle **6**，pinch/clutch **10** | 各类确认帧 |
| `refractory` | 300 ms | **1200 ms** | 两次触发最小间隔（全局） |
| rest/other | 永不触发 | 永不触发 | 只作拒识 |
| `other_margin` | 0 | 目前不启用 |

**事件 → 鼠标**（`Mouse`）：
`index_click` → 左键按下/松开（toggle）；`middle_click` → 右键 toggle；
`pinch` → 滚轮模式；`clutch_thumb_ring` → 离合模式。

**延迟分解**（事件时刻 − 真实动作起点）：
窗长 600 ms + hop 40 ms + 确认帧（4–8 帧 × 40 ms）+ 迟滞 → 实测评估中位 **~0.45–0.55 s**（tap 类）。

## 6. 评估（`evaluate.py`）

- **匹配口径 `overlap`**：事件落在参考区间 `[t0 − 0.05 s, t1 + 0.6 s]` 内即命中；
  一个参考区间最多配一个事件（取区间内最早事件）；未匹配事件 = 误触；
- 指标：逐类命中/总数、召回 = 命中/参考动作数、误触/h = 未匹配事件/回放时长、事件延迟、逐折+合计；
- **测试协议**：5 折留一佩戴；D2 第 6 轮 holdout（跨天）作为外部测试；
- **误触分型**（离线脚本）：把误触事件按"目标区间内多余 / 目标区间外 / 手动块静息/摆臂/free/未标注"分类；
- **已知偏差**：标签与特征同源；无独立人工真值；单种子；A 批从未被测试 → 总分不代表跨人泛化。

## 7. 推理性能

| 项 | 值 |
|---|---|
| 单帧推理 | 0.21 ms 中位，p90 0.24 ms（numpy MLP，CPU） |
| 处理速度 | 1425 帧/s（实时只需 25 帧/s，余量 57×） |
| 部署形态 | 板端 TCP（`rk_stream`）或离线回放；不需要 GPU/ONNX |
| 端到端延迟 | 窗 600 ms + hop 40 ms + 确认帧 4–8 帧 + 解码 → 事件延迟中位 ~0.5 s |

## 8. 当前基线数字（`runs/baseline_20261201c`）

| 口径 | 召回 | 误触/h |
|---|---|---|
| 含 wear03（5 折，380 动作） | 0.892（339/380） | 246 |
| 排除 wear03（4 折，300 动作） | **0.977**（293/300） | 267 |

逐类（含 wear03）：clutch 77/95、index 88/95、middle 80/95、pinch 94/95。
逐折：wear02 0.975/601h、wear03 0.575/168h、wear04 0.975/154h、wear05 0.975/78h、wear06 0.983/222h。

误触分型（229 次/0.93 h）：目标区间内多余 61、目标区间外 59、手动摆臂 31、free 62、
未标注 15、纯静息 1。

## 9. 已知问题与边界（讨论要点）

1. **wear03 弱接触**：召回 0.575；同佩戴内 0.90–1.00 说明可学；根因是绝对幅度特征 + rest 类过宽（报告 37）；
2. **误触偏高**（246/h）：主因是背景/类手势运动；veto 实测无效（报告 34 §5），先治理负样本语义；
3. **D2 域偏移**：跨天负样本能大幅降误触（background 941→126/h），但直接并入曾拖累域内召回（单种子，报告 36）；
4. **特征无 session 归一化**：跨佩戴幅度差异直接进特征；
5. **单种子、A 未测、无独立真值**：结论置信区间宽；
6. 相位硬分界未做（无真值），onset/veto 是后续方向；
7. `other` 的自动生成规则仍基于旧 `ratio_envelope`（DC 口径），待统一到 AC。

## 10. 复跑与文件索引

```powershell
$py='D:\Miniconda3\envs\dl\python.exe'; $env:MKL_THREADING_LAYER='SEQUENTIAL'
cd 'D:\S.S.E\growth\research\ANPX—基于稀疏算法的应用\空鼠\手势识别MLP'
& $py -B check_contract.py                    # 契约（当前 19 项 0 FAIL）
& $py -B run_merge.py --config config_final.json --out runs/<name>   # 5 折留一
& $py -B evaluate.py --model ... --data ... --out ... --config config_final.json
& $py -B D:\S.S.E\_build\qc_d2.py             # D2 通道质检
& $py -B D:\S.S.E\_build\wear03_deep.py       # wear03 错误结构
```

| 内容 | 文件 |
|---|---|
| 标签规则 | `guided.py` + `config_final.json → labels.guided` |
| 特征/窗口 | `common.py`（features_from_cfg）、`dataset.py`（session_windows） |
| 模型/训练 | `train.py`、`common.py`（Model） |
| 解码/推理 | `infer_realtime.py` |
| 评估 | `evaluate.py` |
| 契约 | `check_contract.py` + `_work/契约清单.md` |
| 根因与报告 | `研究/33`（DC 根因）、`研究/34`（基线总结）、`研究/35`（负样本清单）、`研究/36`（D2 消融）、`研究/37`（wear03 机制）、`研究/38`（进度与部署） |
