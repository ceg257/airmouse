# MLP v3 · 20261207_v1（固定版本）

## 是什么
- 数据：v2 10 session + v3 24 组（排除 wear02 卡死）+ 旧负样本 20 session（手动块/D2 dev）
- 标签：pinch/clutch=空格键；index/middle=AC 波形估计；rest=准备相；other=旧负样本；edited_refine=false
- 模型：108→32→16→6 MLP，600ms 窗，C 解码（conf0.85/tap6/hold10/ref1.2s/exit0.45）
- 训练：48 train / 3 val / 3 test（v3 组），早停 epoch16

## 指标（事件级）
- 3 个留出组：52/60 = 0.867；逐类 index 14/15、middle 15/15、pinch 9/15、clutch 14/15
- 误触 253/h；命中延迟中位 557ms
- 三折（480 试次）：423/480 = 0.881，误触 128/h
- D2 holdout：target 9/20（WARN 域偏移）、负类 31/h
- 旧 B 数据：216/400（vs 旧模型 317/400，未在旧 B 目标上训练，WARN）

## 检查
22 PASS / 0 FAIL / 2 WARN（D2 跨天、旧 B 灾难性遗忘警告）；明细 `metrics.json` + `../../_build/mlp_v3_check.json`

## 使用
- 推理配置：`config.json`（C 解码）
- 部署包：`../../deploy_v3_20261207/`（模型+配置+代码+manifest）
- 命令：`python code/infer_realtime.py --model model.npz --config config.json --replay <目录> --mouse dry`

## 限制
- 测试组与训练组同晚同批（12-06），不是跨天/跨人结论；单种子
- 鼠标仅左右键接线；pinch/clutch/IMU 光标未实现
- C 解码 refractory=1.2s 挡 1.2s 内紧邻操作

## 变更记录
- 2026-12-10：修复鼠标点击语义（toggle→点击脉冲 down+up），记录光标位置，回放输出映射日志；离线验收 PASS。
