"""离线验收：Mouse 点击脉冲（不依赖 xdotool）。

用假命令后端验证：
  1) 一次事件 = mousedown + mouseup（成对、同一次 emit 内完成）；
  2) 10 次右键 → 10 对事件，顺序正确；
  3) 触发时记录光标位置；
  4) release_all 能释放残留按键。
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1] / "infer"
sys.path.insert(0, str(PROJ))
from common import load_config
from infer_realtime import Mouse

CFG = load_config(PROJ.parent / "models" / "mlp_v3_20261207_v1" / "config.json")


def main() -> int:
    fails = []
    m = Mouse("xdotool", CFG)
    cmds = []
    m._x = lambda c: cmds.append(c)          # 假注入
    m._cursor = lambda: (640, 360)           # 假光标
    m.click_ms = 1

    # 1) 10 次右键
    cmds.clear()
    for i in range(10):
        out = m.emit("middle_click")
        assert "click" in out, out
    pairs_ok = len(cmds) == 20 and all(
        cmds[2 * i] == "mousedown 3" and cmds[2 * i + 1] == "mouseup 3" for i in range(10))
    if not pairs_ok:
        fails.append(f"右键点击不成对: {cmds}")
    if m.buttons_down:
        fails.append(f"点击后仍有按键残留: {m.buttons_down}")
    if m.last_cursor != (640, 360):
        fails.append(f"未记录光标位置: {m.last_cursor}")

    # 2) 10 次左键
    cmds.clear()
    for _ in range(10):
        m.emit("index_click")
    pairs_ok2 = len(cmds) == 20 and all(
        cmds[2 * i] == "mousedown 1" and cmds[2 * i + 1] == "mouseup 1" for i in range(10))
    if not pairs_ok2:
        fails.append(f"左键点击不成对: {cmds}")

    # 3) 模拟"卡在按下"后 release_all
    m.buttons_down.add(1)
    m.buttons_down.add(3)
    cmds.clear()
    msg = m.release_all()
    if sorted(cmds) != ["mouseup 1", "mouseup 3"] or m.buttons_down:
        fails.append(f"release_all 失败: {cmds} / {msg}")

    # 4) pinch/clutch 仍只提示
    out = m.emit("pinch")
    if "未接线" not in out:
        fails.append(f"pinch 应提示未接线: {out}")

    print("PASS" if not fails else "FAIL")
    for f in fails:
        print(" -", f)
    print("右键命令序列（应为 10 对 down/up）: 已校验")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
