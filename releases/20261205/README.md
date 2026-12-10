# 空鼠周末部署包（识别测试版，C 解码）

## 启动（必须显式传配置）

回放（不碰鼠标）：
    python code/infer_realtime.py --model model.npz --config config_deploy_c.json --replay <录制目录> --mouse dry

实时 TCP（板端 rk_stream 连入）：
    python code/infer_realtime.py --model model.npz --config config_deploy_c.json --tcp 0.0.0.0:9001 --mouse dry

## 检查
    python D:/S.S.E/_build/check_deploy.py --print-cmd

## 已知限制（2026-12-05）
- 鼠标只接左/右键 toggle（xdotool）；pinch=滚轮、clutch=离合 仅打印提示，未接线；
- IMU 光标移动未实现；
- 断线/重连/退出会释放左/右键（本包补丁），但板端注入与断流归位需现场实测；
- C 解码 refractory=1.2s，会挡 1.2s 内的紧邻操作（含 pinch→index 组合）；
- D2 跨天逐类：pinch/middle/clutch 5/5，index 0/5。
