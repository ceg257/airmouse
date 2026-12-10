"""infer_realtime.py — 推理参考实现（回放 / 真实 TCP 流 / 板上部署都用这一份）

链路（与交接文档 02 的时延账一致，但窗口从 1.2 s 缩到 200 ms）：
    手环 → rk_stream → TCP → 本脚本：环形缓冲 → 每 20 个新样本判一次 → 事件解码

三种跑法：
    # 1) 回放一个录制目录（不碰鼠标，验证模型和时延）
    python infer_realtime.py --model runs/v1/model.onnx --replay <录制目录> --mouse dry

    # 2) 接板上推流（板上：rk_stream --server 127.0.0.1 --port 9001 ...）
    python infer_realtime.py --model model.onnx --tcp 0.0.0.0:9001 --mouse xdotool

    # 3) 板子上验证 ONNX 速度
    python infer_realtime.py --model model.onnx --replay <目录> --bench

事件解码规则（可在 config.decision 调）：
  * 单帧置信度 >= conf_min 才算候选类，否则当"无动作"；
  * 连续 confirm_frames 帧同类 → 触发一次；一次动作只触发一次（run 内不重复）；
  * 触发后 refractory_ms 内不再触发（防一次动作被判成两次 → toggle 翻回去）。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from common import StreamFrontend, check_preprocessing, features, features_from_cfg, load_config, softmax


class Predictor:
    """统一封装：numpy 或 ONNX。输入永远是 (T, 9) 原始量纲窗口。"""

    def __init__(self, model_path: str | Path, cfg: dict):
        self.cfg = cfg
        self.path = Path(model_path)
        self.ms = []
        if self.path.suffix.lower() == ".onnx":
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self.sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
            self.kind = "onnx"
            metadata = self.sess.get_modelmeta().custom_metadata_map
            if "config" not in metadata:
                raise ValueError("旧ONNX缺少前处理配置；请从npz重新导出后使用")
            check_preprocessing(json.loads(metadata["config"]), cfg)
        else:
            from common import Model
            self.model = Model.load(self.path)
            check_preprocessing(self.model.config, cfg)
            self.kind = "numpy"
        self.classes = self._classes()

    def _classes(self) -> list[str]:
        if self.kind == "onnx":
            meta = self.sess.get_modelmeta().custom_metadata_map
            if "classes" in meta:
                return json.loads(meta["classes"])
            return [f"class{i}" for i in range(self.sess.get_outputs()[0].shape[-1])]
        return list(self.model.classes)

    def probs(self, window: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        if self.kind == "onnx":
            logits = self.sess.run(None, {"emg": window[None].astype(np.float32)})[0][0]
        else:
            logits = self.model.forward(features_from_cfg(window, self.cfg))
        self.ms.append((time.perf_counter() - t0) * 1000.0)
        return softmax(np.asarray(logits, dtype=np.float64))


class Pipeline:
    """环形缓冲 + 决策节拍。push() 喂样本块，返回本次触发的事件列表。"""

    def __init__(self, pred: Predictor, cfg: dict):
        self.pred = pred
        self.cfg = cfg
        self.T = cfg["window"]["window_samples"]
        self.hop = cfg["window"]["hop_samples"]
        self.buf = np.zeros((0, cfg["device"]["emg_channels"]), np.float32)
        self.total = 0
        self.last_infer = None
        self.classes = pred.classes
        self.rest = cfg["decision"].get("rest_label", "rest")
        self.conf_min = float(cfg["decision"]["conf_min"])
        self.confirm = int(cfg["decision"]["confirm_frames"])
        self.per_class_confirm = cfg["decision"].get("per_class_confirm", {})
        self.other_margin = float(cfg["decision"].get("other_margin", 0.0))
        self.other_index = self.classes.index("other") if "other" in self.classes else None
        self.exit_min = self.conf_min * float(cfg["decision"].get("exit_ratio", 1.0))
        self.refractory = float(cfg["decision"]["refractory_ms"]) / 1000.0
        self.run_cls, self.run_len = None, 0
        self.last_fire_t = -1e9
        self.frames = 0
        self.t_first = None
        self.t_last = None
        self.events: list[dict] = []

    # ------------------------------------------------------------------ 主入口
    def push(self, block: np.ndarray, t_end: float) -> list[dict]:
        """block: (bs, 9) 按时间顺序的新样本；t_end: 这一块最后一个样本的时间（秒）"""
        block = np.asarray(block, np.float32)
        self.buf = np.concatenate([self.buf, block], axis=0)
        if len(self.buf) > self.T + self.hop * 2:
            self.buf = self.buf[-(self.T + self.hop):]
        self.total += len(block)
        if self.t_first is None:
            self.t_first = t_end
        self.t_last = t_end
        events = []
        while (self.total >= self.T and
               (self.last_infer is None or self.total - self.last_infer >= self.hop)):
            if self.last_infer is None:
                self.last_infer = self.total
            else:                                  # 对齐到 hop 网格，避免累积漂移
                self.last_infer += self.hop * ((self.total - self.last_infer) // self.hop)
            lag = self.total - self.last_infer
            win = self.buf[-self.T - lag:] if lag else self.buf[-self.T:]
            win = win[:self.T]
            p = self.pred.probs(win)
            self.frames += 1
            ev = self._decode(p, t_end)
            if ev:
                events.append(ev)
                self.events.append(ev)
        return events

    # ------------------------------------------------------------------ 判决
    def _decode(self, p: np.ndarray, t: float) -> dict | None:
        """迟滞版判决：进入要 conf_min，留在 run 里只要 conf_min×exit_ratio。

        exit_ratio=1.0 就是原来的硬阈值行为。迟滞的作用是把"确认帧数"和"单帧阈值"解耦：
        可以要求连续 5 帧证据（过滤短促假 run），同时容忍真动作中间掉一两帧。
        """
        i = int(np.argmax(p))
        cand, pc = self.classes[i], float(p[i])
        margin_ok = (self.other_margin <= 0.0 or self.other_index is None
                     or pc - float(p[self.other_index]) >= self.other_margin)
        if not margin_ok:
            self.run_cls, self.run_len = None, 0
        elif self.run_cls is not None and cand == self.run_cls and pc >= self.exit_min:
            self.run_len += 1
        elif pc >= self.conf_min:
            self.run_cls, self.run_len = cand, 1
        else:
            self.run_cls, self.run_len = None, 0
        confirm = int(self.per_class_confirm.get(self.run_cls, self.confirm))
        if (self.run_cls and self.run_cls not in {self.rest, "rest", "other"} and self.run_len == confirm
                and t - self.last_fire_t >= self.refractory):
            self.last_fire_t = t
            return {"t": round(float(t), 3), "cls": self.run_cls, "prob": round(pc, 4),
                    "runner_up": self.classes[int(np.argsort(p)[-2])],
                    "runner_prob": round(float(np.sort(p)[-2]), 4)}
        return None

    def latency_ms(self) -> tuple[float, float]:
        a = np.asarray(self.pred.ms[-200:])
        return (float(np.median(a)), float(np.percentile(a, 90))) if len(a) else (0.0, 0.0)


# ---------------------------------------------------------------------- 数据源
def replay(folder: Path, cfg: dict, block: int | None = None):
    """按设备打包节奏（默认 12 样本/包）回放 emg.csv。

    与训练保持一致：cfg.device.notch_hz 非空时，先对整段做同样的工频陷波再切块。
    """
    block = block or cfg["device"]["emg_frame_samples"]
    rows = []
    with open(folder / "emg.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["timeline_s"]), [float(r[f"ch{i}"]) for i in range(1, 10)]))
    hz = cfg["device"].get("notch_hz")
    arr = np.array([c[1] for c in rows], np.float32) if rows else np.zeros((0, 9), np.float32)
    if hz and len(arr):
        from common import notch, notch_iir
        if str(cfg["device"].get("notch_mode", "fft")) == "iir":
            arr, _ = notch_iir(arr, cfg["device"]["emg_hz"], float(hz),
                               float(cfg["device"].get("notch_q", 30.0)))
        else:
            arr = notch(arr, cfg["device"]["emg_hz"], float(hz),
                        float(cfg["device"].get("notch_width", 2.0)))
    if cfg.get("features", {}).get("session_gain", False) and len(arr):
        # 与训练一致：用开头 30 s 的每通道增益把绝对幅度换成相对幅度
        from common import channel_gain, channel_gain_quiet
        fn = channel_gain_quiet if str(cfg["features"].get("gain_mode", "plain")) == "quiet" else channel_gain
        g = fn(arr, cfg["device"]["emg_hz"], float(cfg["features"].get("gain_window_s", 30.0)))
        arr = arr / g[None, :]
    for i in range(0, len(rows), block):
        chunk = rows[i:i + block]
        yield arr[i:i + block], chunk[-1][0]


def run_replay(folder: Path, pipe: Pipeline, cfg: dict, bench: bool = False, verbose: bool = True):
    t0 = time.perf_counter()
    n_blocks = 0
    for block, t_end in replay(folder, cfg):
        n_blocks += 1
        for ev in pipe.push(block, t_end):
            if verbose:
                print(f"  >> {ev['t']:8.3f}s  {ev['cls']:20s} p={ev['prob']:.3f} "
                      f"(次高 {ev['runner_up']} {ev['runner_prob']:.3f})")
    dt = time.perf_counter() - t0
    med, p90 = pipe.latency_ms()
    if verbose or bench:
        print(f"\n[{folder.name}] {n_blocks} 包 / {pipe.frames} 帧 / 触发 {len(pipe.events)} 次")
        print(f"  单帧推理 中位 {med:.2f} ms  p90 {p90:.2f} ms；回放总耗时 {dt:.2f}s")
        if pipe.frames:
            print(f"  处理速度 {pipe.frames / dt:.0f} 帧/s（实时只需 {1000 / cfg['window']['hop_ms']:.0f} 帧/s）")
    return pipe.events


def run_tcp(addr: str, pipe: Pipeline, cfg: dict, mouse: str):
    from rk_protocol import TYPE_EMG, TcpSource

    host, port = addr.rsplit(":", 1)
    port = int(port)
    frontend = StreamFrontend(cfg)
    mouse_driver = Mouse(mouse, cfg)

    def on_connect():
        print(f"  [safety] 重连：{mouse_driver.release_all()}", flush=True)
        frontend.reset()
        pipe.buf = np.zeros((0, cfg["device"]["emg_channels"]), np.float32)
        pipe.total, pipe.last_infer = 0, None
        pipe.run_cls, pipe.run_len = None, 0
        pipe.last_fire_t = -1e9

    def on_frame(fr):
        if fr.kind != TYPE_EMG:
            return
        blk = np.asarray(fr.data, np.float32).T          # (count, 9)，必须按 count 截断
        t = (fr.ts_ms + 0.0) / 1000.0 + blk.shape[0] / cfg["device"]["emg_hz"]
        blk = frontend.process(blk)
        for ev in pipe.push(blk, t):
            act = mouse_driver.emit(ev["cls"])
            print(f"  >> {ev['cls']:20s} p={ev['prob']:.3f}  → {act}")

    src = TcpSource(host, port, on_frame, on_status=lambda m: print(m, flush=True),
                    on_connect=on_connect)
    src.start()
    print(f"[tcp] 等待 rk_stream 连入 {host}:{port}（Ctrl-C 退出）")
    try:
        while True:
            time.sleep(5.0)
            med, p90 = pipe.latency_ms()
            print(f"[stat] 帧 {pipe.frames} 单帧 {med:.2f}ms (p90 {p90:.2f}) 触发 {len(pipe.events)}")
    except KeyboardInterrupt:
        print(f"  [safety] 退出：{mouse_driver.release_all()}", flush=True)
        src.stop()


class Mouse:
    """事件 → 鼠标动作。dry 只打印；xdotool 走系统命令（板上可用）。

    2026-12-10 修复点击语义：
      * 一次确认事件 = 一次完整 click（mousedown→mouseup），不再用 toggle；
        避免"一次手势把键留在按下状态"；
      * 触发时记录光标位置（xdotool getmouselocation），便于验收菜单位置；
      * release_all() 在断线/退出时释放可能按下的键。
    """

    BUTTONS = {"index_click": ("左键", 1), "middle_click": ("右键", 3)}
    NEVER = {
        "pinch": "（未接线）滚轮模式 toggle",
        "clutch_thumb_ring": "（未接线）离合 toggle",
        "clutch_three_open": "（未接线）离合 toggle",
    }

    def __init__(self, backend: str, cfg: dict):
        self.backend = backend
        self.cfg = cfg
        self.buttons_down: set[int] = set()
        self.last_cursor: tuple[int, int] | None = None
        self.click_ms = int(cfg.get("decision", {}).get("click_pulse_ms", 60))

    def _cursor(self):
        """当前光标位置（xdotool）；dry 模式返回 None。"""
        if self.backend != "xdotool":
            return None
        import subprocess
        try:
            out = subprocess.run(["xdotool", "getmouselocation", "--shell"],
                                 capture_output=True, text=True, timeout=0.2).stdout
            x = y = None
            for line in out.splitlines():
                if line.startswith("X="):
                    x = int(line[2:])
                elif line.startswith("Y="):
                    y = int(line[2:])
            return (x, y) if x is not None and y is not None else None
        except Exception:
            return None

    def emit(self, cls: str) -> str:
        if cls in self.BUTTONS:
            name, btn = self.BUTTONS[cls]
            pos = self._cursor()
            if pos is not None:
                self.last_cursor = pos
            self.buttons_down.add(btn)
            self._x(f"mousedown {btn}")
            time.sleep(self.click_ms / 1000.0)
            self._x(f"mouseup {btn}")
            self.buttons_down.discard(btn)
            loc = f"@({pos[0]},{pos[1]})" if pos else "@cursor"
            return f"{name} click {loc} (pulse {self.click_ms}ms)"
        return self.NEVER.get(cls, cls)

    def release_all(self) -> str:
        acts = []
        for btn in sorted(self.buttons_down):
            self._x(f"mouseup {btn}")
            acts.append(f"鼠标键{btn}已释放")
        self.buttons_down.clear()
        return "；".join(acts) or "无按住键"

    def _x(self, cmd: str):
        if self.backend == "xdotool":
            import subprocess
            subprocess.Popen(["xdotool", *cmd.split()])


# ---------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="空鼠手势推理（回放/实时）")
    ap.add_argument("--model", required=True, help="model.onnx（推荐）或 model.npz")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--replay", default=None, help="录制目录（含 emg.csv）")
    ap.add_argument("--tcp", default=None, help="监听地址，例如 0.0.0.0:9001")
    ap.add_argument("--mouse", default="dry", choices=["dry", "xdotool"])
    ap.add_argument("--bench", action="store_true", help="只测速度，不打印每次触发")
    ap.add_argument("--out", default=None, help="把触发的 JSONL 写到这里，供 evaluate.py 用")
    a = ap.parse_args()

    cfg = load_config(a.config)
    pipe = Pipeline(Predictor(a.model, cfg), cfg)
    if a.replay:
        run_replay(Path(a.replay), pipe, cfg, bench=a.bench, verbose=not a.bench)
        if not a.bench:
            driver = Mouse(a.mouse, cfg)
            print(f"[mouse/{a.mouse}] 回放事件输出映射（验收用）：")
            for ev in pipe.events:
                print("  =>", driver.emit(ev["cls"]))
    elif a.tcp:
        run_tcp(a.tcp, pipe, cfg, a.mouse)
    else:
        raise SystemExit("--replay <目录> 或 --tcp <host:port> 二选一")
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in pipe.events),
                               encoding="utf-8")
        print(f"事件写入 {a.out}")


if __name__ == "__main__":
    main()
