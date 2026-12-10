"""dataset.py — 把 Wave Studio 3 的录制目录直接变成训练窗口

输入（采集工具已产出，不需要任何手工 CSV）：
    recordings/20261116_200856_720938/
        emg.csv       segment, block_device_ms, sample_index, estimated_device_s,
                      timeline_s, host_unix_ns, host_monotonic_ns, ch1..ch9
        events.csv    host_unix_ns, host_monotonic_ns, timeline_s, segment, label, event(start/end)
        metadata.json schema=3

规则（与 README「打标口径」一致，改动需同步文档）：
  * 标签只来自 events.csv 的 start/end 区间；未标注时间不当作 rest；人工编辑 session 仅将远离动作的活跃窗标 other。
  * 正样本：动作区间占窗口时长 >= min_window_coverage（默认 0.5）。
  * 负样本(rest)：窗口**完全**落在 rest 标签区间内。
  * 窗口跨越时间间断（断连/重连/time 回退）→ 丢弃，不插值。
  * 划分按 session（一个录制目录）整块分，绝不按窗口随机分。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from common import EMG_COLS, channel_gain, channel_gain_quiet, features, load_config, notch, notch_iir

GAP_FACTOR = 2.5      # 兼容旧调用；实际阈值见 config.device.gap_ms
CLIP_LEVEL = 32000    # int16 近饱和判定


def gap_s(cfg: dict) -> float:
    """时间间断阈值：设备块间隔实测 19/20/29/30 ms，12 样本按 500 Hz 展开是 24 ms，
    块边界 dt 会到 ~10 ms；丢一个包约 24 ms。默认 60 ms（≈2.5 个包）才算真断点。"""
    return float(cfg.get("device", {}).get("gap_ms", 60)) / 1000.0


# ----------------------------------------------------------------------------- 读录制
def read_emg(session: Path, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ (t 秒, x (T,9) float32 原始量纲, segment (T,) int)。

    cfg 里给了 `device.notch_hz` 就先做工频陷波（离线整段 FFT）——训练与评估必须一致，
    否则模型看到的是两套信号。
    """
    path = session / "emg.csv"
    t, x, seg = [], [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        if "timeline_s" not in (rd.fieldnames or []):
            raise ValueError(f"{path.name} 是旧 v1 格式（没有 timeline_s），"
                             "请用 Wave Studio 3 重录，不要混用旧导出")
        for row in rd:
            t.append(float(row["timeline_s"]))
            seg.append(int(row["segment"]))
            x.append([float(row[c]) for c in EMG_COLS])
    if not t:
        raise ValueError(f"{path} 没有数据")
    t = np.array(t)
    if np.any(np.diff(t) <= 0):
        raise ValueError("timeline_s 不是严格递增（旧 schema=2 的显示轴会回退）——"
                         "这类录制不能用于训练，请用 Wave Studio 3（schema=3）重录")
    x = np.array(x, dtype=np.float32)
    if cfg:
        hz = cfg.get("device", {}).get("notch_hz")
        if hz:
            if str(cfg["device"].get("notch_mode", "fft")) == "iir":
                x, _ = notch_iir(x, cfg["device"]["emg_hz"], float(hz),
                                 float(cfg["device"].get("notch_q", 30.0)))
            else:
                x = notch(x, cfg["device"]["emg_hz"], float(hz),
                          float(cfg["device"].get("notch_width", 2.0)))
    return t, x, np.array(seg)


def read_intervals(session: Path, t_end: float, cfg: dict | None = None,
                   x: np.ndarray | None = None, t: np.ndarray | None = None) -> list[dict]:
    """events.csv → [{label, seg, t0, t1}]。

    两种标签来源，由 config.labels.mode 决定（默认 auto）：
      * manual —— F5/F6 手打的 start/end 区间（本函数下半段）
      * guided —— 引导采集的三相提示 + 肌电起点（guided.py）
    auto 时按 events.csv 的 label 列长得像不像 JSON 自动判定。
    """
    mode = str((cfg or {}).get("labels", {}).get("mode", "auto"))
    if cfg and (session / "events.edited.csv").exists():
        from guided import intervals as guided_intervals
        return guided_intervals(session, cfg, x=x, t=t)[0]
    if mode != "manual":
        from guided import intervals as guided_intervals, is_guided
        if mode == "guided" or is_guided(session):
            ivs, _ = guided_intervals(session, cfg, x=x, t=t)
            return ivs

    return read_manual_intervals(session, t_end)


def read_manual_intervals(session: Path, t_end: float) -> list[dict]:
    """Read explicit start/end labels without consulting edited/guided labels."""
    path = session / "events.csv"
    if not path.exists():
        return []
    out, open_ = [], None
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label, ev = row["label"], row["event"]
            t = float(row["timeline_s"])
            seg = int(row["segment"])
            if ev == "start":
                if open_ is not None:            # 理论上不会连着两个 start，保险起见按中断处理
                    out.append(open_)
                open_ = {"label": label, "seg": seg, "t0": t, "t1": None}
            elif ev == "end":
                if open_ is None:                # 孤立的 end，忽略该行而不是整段报错
                    continue
                open_["t1"] = t
                out.append(open_)
                open_ = None
    if open_ is not None:
        open_["t1"] = t_end
        out.append(open_)
    good = []
    for iv in out:
        if iv["t1"] is None or not (iv["t1"] > iv["t0"]):
            continue
        good.append(iv)
    return good



def _has_guide_start(session: Path) -> bool:
    event_path = session / "events.csv"
    if not event_path.exists():
        return False
    with open(event_path, encoding="utf-8-sig", newline="") as f:
        return any(row.get("event") == "guide_session_start" for row in csv.DictReader(f))


def read_manual_segments(session: Path) -> dict:
    """Explicit manual blocks: first rest=quiet, second rest=arm movement.

    Guided sessions and unfinished start/end pairs supply no manual negatives.
    Extra rest intervals are unknown; free is returned but never supervised.
    """
    out = {"quiet_rest": [], "arm_move": [], "free": []}
    event_path = session / "events.csv"
    if not event_path.exists():
        return out
    with open(event_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if any(row["event"] == "guide_session_start" for row in rows):
        return out
    ivs, pending = [], {}
    for row in rows:
        key = (row["label"], int(row["segment"]))
        if row["event"] == "start":
            pending[key] = float(row["timeline_s"])
        elif row["event"] == "end" and key in pending:
            t0, t1 = pending.pop(key), float(row["timeline_s"])
            if t1 > t0:
                ivs.append({"label": key[0], "seg": key[1], "t0": t0, "t1": t1})
    rests = sorted((iv for iv in ivs if iv["label"] == "rest"), key=lambda iv: iv["t0"])
    out["quiet_rest"] = rests[:1]
    out["arm_move"] = rests[1:2]
    out["free"] = [iv for iv in ivs if iv["label"] == "free"]
    return out


def protection_intervals(t: np.ndarray, x: np.ndarray, seg: np.ndarray,
                         intervals: list[dict], cfg: dict) -> list[dict]:
    """Rise-on connected activity touching a core, excluding all action cores.

    Never join across a device gap. The padded core is clipped to the selected
    activity, so it cannot manufacture a protected region in unobserved time.
    """
    from guided import rise_score
    g = cfg.get("labels", {}).get("guided", {})
    score = rise_score(x, cfg["device"]["emg_hz"], g.get("envelope_ms", 25))
    active = score >= float(g.get("rise_on", 0.3))
    pad = max(0.0, float(cfg.get("labels", {}).get("protect_pad_s", 0.5)))
    ignore = set(cfg["ignore_labels"]) | {"rest", "other", "free"}
    actions = [iv for iv in intervals
               if cfg["label_to_class"].get(iv["label"], iv["label"]) not in ignore]
    out = []
    for i0, i1 in split_runs(t, seg, gap_s(cfg)):
        edges = np.diff(np.r_[False, active[i0:i1], False].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            lo, hi = float(t[i0 + a]), float(t[i0 + b - 1]) + 1 / cfg["device"]["emg_hz"]
            cores = [iv for iv in actions if iv["seg"] == int(seg[i0])
                     and iv["t0"] < hi and iv["t1"] > lo]
            if not cores:
                continue
            # All non-core activity is protected; padding within this same
            # activity is a subset of that region after subtracting the cores.
            spans = [(lo, hi)] + [(max(lo, iv["t0"] - pad), min(hi, iv["t1"] + pad))
                                   for iv in cores]
            parts = [(min(a for a, _ in spans), max(b for _, b in spans))]
            for iv in cores:
                parts = [(a, min(b, iv["t0"])) for a, b in parts if a < iv["t0"]] + [
                    (max(a, iv["t1"]), b) for a, b in parts if b > iv["t1"]]
            out.extend({"seg": int(seg[i0]), "t0": a, "t1": b}
                       for a, b in parts if b > a)
    return out


def split_runs(t: np.ndarray, seg: np.ndarray, gap: float) -> list[tuple[int, int]]:
    """按 segment 与时间间断切成连续段，返回 [(i0, i1)] 左闭右开。"""
    runs, start = [], 0
    for i in range(1, len(t)):
        if seg[i] != seg[i - 1] or (t[i] - t[i - 1]) > gap:
            runs.append((start, i))
            start = i
    if start < len(t):
        runs.append((start, len(t)))
    return runs


# ----------------------------------------------------------------------------- 质量检查
def qc_session(session: Path, cfg: dict) -> dict:
    fs = cfg["device"]["emg_hz"]
    t, x, seg = read_emg(session, cfg)
    dts = np.diff(t)
    gap = gap_s(cfg)
    n_gap = int(np.sum(dts > gap)) + int(np.sum(seg[1:] != seg[:-1]))
    runs = split_runs(t, seg, gap)
    std = x.std(axis=0)
    clip = float(np.mean(np.abs(x) >= CLIP_LEVEL))
    meta = {}
    mp = session / "metadata.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    return {
        "session": session.name,
        "samples": int(len(t)),
        "duration_s": round(float(runs[-1][1] - runs[0][0]) / fs, 2) if runs else 0.0,
        "fs_median": round(float(1.0 / np.median(dts)), 3) if len(dts) else 0.0,
        "gaps": n_gap,
        "longest_gap_s": round(float(dts.max()), 3) if len(dts) else 0.0,
        "dead_channels": [i + 1 for i in range(x.shape[1]) if std[i] < 1.0],
        "clipped_frac": round(clip, 5),
        "source": meta.get("source"),
    }


def qc_intervals(intervals: list[dict], label_map: dict, ignore: set) -> dict:
    per = {}
    for iv in intervals:
        cls = label_map.get(iv["label"], iv["label"])
        if cls in ignore:
            continue
        per.setdefault(cls, []).append(iv["t1"] - iv["t0"])
    return {
        "counts": {k: len(v) for k, v in sorted(per.items())},
        "median_s": {k: round(float(np.median(v)), 3) for k, v in sorted(per.items())},
    }


# ----------------------------------------------------------------------------- 窗口构建
def session_windows(session: Path, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    """→ windows (N,T,9), y (N,), stats dict（标签名→窗口数）"""
    fs = cfg["device"]["emg_hz"]
    n, hop = cfg["window"]["window_samples"], cfg["train"]["train_hop_samples"]
    bins = cfg["features"]["bins"]
    label_map, ignore = cfg["label_to_class"], set(cfg["ignore_labels"])
    min_cov = float(cfg["train"]["min_window_coverage"])

    other_mode = str(cfg.get("labels", {}).get("other_mode", "auto"))
    if other_mode not in {"auto", "explicit"}:
        raise ValueError(f"Unknown other_mode: {other_mode}")
    explicit = other_mode == "explicit"
    t, x, seg = read_emg(session, cfg)
    gstats = None
    from guided import intervals as guided_intervals, is_guided, ratio_envelope
    if ((session / "events.edited.csv").exists() or
            (is_guided(session) and str(cfg.get("labels", {}).get("mode", "auto")) != "manual")):
        intervals, gstats = guided_intervals(session, cfg, x=x, t=t, segments=seg)
    else:
        intervals = read_intervals(session, float(t[-1]), cfg, x=x, t=t)
    runs = split_runs(t, seg, gap_s(cfg))
    # 严格兼容旧 session：仅人工编辑标签路径启用新增 other 窗口。
    # other 负例对"所有引导 session"开放，而不只是有人工改标的 session：
    # 第一批（数据集_01）没有改标文件，此前完全产不出 other，导致两批训练分布不一致。
    other_enabled = ("other" in cfg["classes"] and bool(gstats)
                     and (bool(gstats.get("source") == "edited")
                          or not bool(cfg.get("labels", {}).get("other_requires_edited", False))))
    dead_zone = float(cfg.get("labels", {}).get("dead_zone_s", 0.25))
    manual = read_manual_segments(session) if explicit else None
    manual_block = explicit and not _has_guide_start(session)
    # 2026-12-03 语义修复：auto 模式手动块按段处理——
    #   第一段 rest（静息）→ rest；第二段 rest（手臂运动）→ other；free → unknown（不监督）。
    if not explicit and not _has_guide_start(session):
        mn = read_manual_segments(session)
        if mn["quiet_rest"] or mn["arm_move"]:
            intervals = [iv for iv in intervals
                         if label_map.get(iv["label"], iv["label"]) != "rest"]
            for iv in mn["quiet_rest"]:
                intervals.append(dict(label="rest", seg=iv["seg"], t0=iv["t0"], t1=iv["t1"]))
            if "other" in cfg["classes"]:
                for iv in mn["arm_move"]:
                    intervals.append(dict(label="other", seg=iv["seg"], t0=iv["t0"], t1=iv["t1"]))
    if manual_block:
        intervals = [iv for iv in intervals if label_map.get(iv["label"], iv["label"]) != "rest"] + manual["quiet_rest"]
    protect = protection_intervals(t, x, seg, intervals, cfg) if explicit else []
    unknown = {"protect": 0, "unknown": 0, "free": 0}
    sampled_at = {}
    if other_enabled and not explicit:
        g = cfg["labels"]["guided"]
        r = ratio_envelope(x, fs, g["envelope_ms"])
        active_threshold = float(cfg.get("labels", {}).get("other_active_ratio", 1.5)) * float(np.median(r))

    # 本 session 出现过的类别名，rest 排在最前面（供 rest 降采样判定）
    present = [label_map.get(iv["label"], iv["label"]) for iv in intervals]
    name_of = [c for c in dict.fromkeys(present) if c not in ignore]
    if "rest" in name_of:
        name_of = ["rest"] + [c for c in name_of if c != "rest"]

    if (other_enabled or (manual_block and manual["arm_move"])) and "other" not in name_of:
        name_of.append("other")
    wins, ys, cov_hist = [], [], []
    for i0, i1 in runs:
        seg_id = int(seg[i0])
        seg_iv = [iv for iv in intervals if iv["seg"] == seg_id
                  and iv["t1"] > t[i0] and iv["t0"] < t[i1 - 1]]
        seg_actions = [iv for iv in intervals if iv["seg"] == seg_id
                       and label_map.get(iv["label"], iv["label"]) not in ignore | {"rest", "other"}]
        if not seg_iv and not other_enabled and not explicit:
            continue
        tt = t[i0:i1]
        xx = x[i0:i1]
        for end in range(n - 1, len(tt), hop):
            b0 = end - n + 1
            w_t0, w_t1 = tt[b0], tt[end] + 1.0 / fs
            w_len = w_t1 - w_t0
            if explicit and manual_block and any(iv["seg"] == seg_id and
                    min(w_t1, iv["t1"]) > max(w_t0, iv["t0"]) for iv in manual["free"]):
                unknown["free"] += 1
                continue
            best, best_cls, second, rest_cov, other_cov = 0.0, None, 0.0, 0.0, 0.0
            for iv in seg_iv:
                ov = min(w_t1, iv["t1"]) - max(w_t0, iv["t0"])
                if ov <= 0:
                    continue
                cls = label_map.get(iv["label"], iv["label"])
                if cls in ignore:
                    continue
                frac = ov / w_len
                if cls == "rest":
                    rest_cov = max(rest_cov, frac)
                elif cls == "other":
                    other_cov = max(other_cov, frac)
                elif frac > best:
                    best, best_cls, second = frac, cls, best
                elif frac > second:
                    second = frac
            if best >= min_cov and (other_enabled or second < 0.35):
                wins.append(xx[b0:end + 1])
                ys.append(best_cls)
                cov_hist.append(best)
            elif other_cov >= min_cov and "other" in cfg["classes"]:
                wins.append(xx[b0:end + 1])
                ys.append("other")
                cov_hist.append(0.0)
            elif rest_cov >= (1.0 - 1e-9 if explicit else 1.0 - 1.5 / (w_len * fs)):   # 完全落在 rest 区间（容 1 个样本误差）
                wins.append(xx[b0:end + 1])
                if manual_block:
                    key = "quiet_rest"
                    if w_t0 < sampled_at.get(key, -float("inf")) + 0.1 - 1e-9:
                        wins.pop()
                        continue
                    sampled_at[key] = w_t0
                ys.append("rest")
                cov_hist.append(1.0)
            elif explicit:
                arm = next((iv for iv in manual["arm_move"] if iv["seg"] == seg_id
                            and (min(w_t1, iv["t1"]) - max(w_t0, iv["t0"])) / w_len >= 0.5), None)
                if arm is not None and "other" in cfg["classes"]:
                    if w_t0 >= sampled_at.get("arm_move", -float("inf")) + 0.1 - 1e-9:
                        wins.append(xx[b0:end + 1])
                        ys.append("other")
                        cov_hist.append(0.0)
                        sampled_at["arm_move"] = w_t0
                elif any(iv["seg"] == seg_id and min(w_t1, iv["t1"]) > max(w_t0, iv["t0"])
                         for iv in protect):
                    unknown["protect"] += 1
                else:
                    unknown["unknown"] += 1
            elif other_enabled:
                gap = min((max(0.0, iv["t0"] - w_t1, w_t0 - iv["t1"])
                           for iv in seg_actions), default=float("inf"))
                if (gap > dead_zone and
                        np.percentile(r[i0 + b0:i0 + end + 1], 75) >= active_threshold):
                    wins.append(xx[b0:end + 1])
                    ys.append("other")
                    cov_hist.append(0.0)

    stats = {"session": session.name, "windows": len(ys), "per_class": {}, "guided": gstats}
    if explicit:
        stats["discarded"] = unknown
        stats["manual_segments"] = manual
        stats["protection_intervals"] = len(protect)
    if not wins:
        stats["guided"] = gstats
        return np.zeros((0, n, 9), np.float32), np.zeros(0, np.int64), stats

    W = np.stack(wins).astype(np.float32)
    if cfg.get("features", {}).get("session_gain", False):
        # 把绝对幅度换成相对幅度：除以每通道增益（前 30 s 估计，因果、部署可复现）
        fn = channel_gain_quiet if str(cfg["features"].get("gain_mode", "plain")) == "quiet" else channel_gain
        g = fn(x, fs, float(cfg["features"].get("gain_window_s", 30.0)))
        W = W / g[None, None, :]
    ynames = np.array(ys)
    classes = [c for c in name_of if c in set(ys)]
    cls_index = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_index[c] for c in ynames], np.int64)

    # rest / other 各自按动作窗口数截断；纯负例使用独立预算。共用确定性 rng。
    # 例外：手动块（只有 rest / arm-rest，没有动作）不能按"动作窗×3"截断，
    # 否则整段负样本只剩 3 个窗口——那正是我们特意采的"手臂运动 rest"。
    act = int(np.sum(~np.isin(ynames, ["rest", "other"])))
    if act == 0:
        cap = int(cfg["train"].get("background_cap_no_action", 200000))
    else:
        cap = int(cfg["train"].get("rest_cap_ratio", 3.0) * act)
    keep_mask = np.ones(len(y), dtype=bool)
    for background in ("rest", "other"):
        candidates = np.flatnonzero(ynames == background)
        if explicit and (manual_block or background == "other"):
            budget = max(0, int(cfg.get("labels", {}).get("other_cap_per_wear", 3000)))
            if len(candidates) > budget:
                keep_mask[candidates] = False
                keep_mask[candidates[np.linspace(0, len(candidates) - 1, budget, dtype=int)]] = True
            continue
        if len(candidates) > cap:
            keep_mask[candidates] = False
            keep_mask[rng.choice(candidates, size=cap, replace=False)] = True
    W, y, ynames = W[keep_mask], y[keep_mask], ynames[keep_mask]
    stats["windows_before_cap"] = stats["windows"]
    stats["windows"] = len(y)

    for c in classes:
        stats["per_class"][c] = int(np.sum(ynames == c))
    stats["classes"] = classes
    return W, y, stats


# ----------------------------------------------------------------------------- 划分
def discover(data_dir: Path) -> list[Path]:
    out = [p for p in sorted(data_dir.rglob("emg.csv")) if (p.parent / "events.csv").exists()]
    # 数据质量排除清单（如卡死通道）：EXCLUDED.json 里的 session 不参与训练/评估。
    excluded = set()
    ex = data_dir / "EXCLUDED.json"
    if not ex.exists() and (data_dir.parent / "EXCLUDED.json").exists():
        ex = data_dir.parent / "EXCLUDED.json"
    if ex.exists():
        try:
            excluded = set(json.loads(ex.read_text(encoding="utf-8")).get("sessions", []))
        except (OSError, ValueError):
            excluded = set()
    return [p.parent for p in out if p.parent.name not in excluded]


def subject_of(session: Path) -> str:
    """读 metadata.json 的 subject_wear（采集工具里的"受试者/佩戴编号"）。

    换人 = 特征分布整体变，混训会让模型学"这是谁的手"。所以训练前必须按人分组核对。
    """
    mp = session / "metadata.json"
    if not mp.exists():
        return "unknown"
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except ValueError:
        return "unknown"
    return str(meta.get("subject_wear") or "unknown")


def assign_splits(sessions: list[Path], n_test: int | None, n_val: int | None) -> dict[str, str]:
    names = [s.name for s in sessions]
    if len(names) < 3:
        raise ValueError(f"至少需要 3 个 session（当前 {len(names)} 个）："
                         "1 训练 + 1 验证 + 1 测试，且必须跨 session 划分")
    n_test = n_test if n_test is not None else max(1, round(len(names) * 0.2))
    n_val = n_val if n_val is not None else 1
    if n_test + n_val >= len(names):
        raise ValueError("测试/验证 session 数过多，训练集为空")
    return {n: ("test" if i >= len(names) - n_test
                else "val" if i >= len(names) - n_test - n_val
                else "train")
            for i, n in enumerate(names)}


# ----------------------------------------------------------------------------- CLI（只看数据质量）
def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="检查录制数据质量 / 统计各类事件数")
    ap.add_argument("--data", required=True, help="recordings 根目录（递归找 emg.csv+events.csv）")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    ap.add_argument("--splits-out", default=None, help="把划分写成 JSON 便于复现")
    a = ap.parse_args()

    cfg = load_config(a.config)
    fs = cfg["device"]["emg_hz"]
    sessions = discover(Path(a.data))
    if not sessions:
        raise SystemExit(f"{a.data} 下没有找到 emg.csv + events.csv")

    print(f"发现 {len(sessions)} 个 session\n")
    label_map, ignore = cfg["label_to_class"], set(cfg["ignore_labels"])
    rng = np.random.default_rng(cfg["train"]["seed"])
    refined_before, refined_after = {}, {}
    for s in sessions:
        try:
            q = qc_session(s, cfg)
            iv = qc_intervals(read_intervals(s, 0.0, cfg), label_map, ignore)
            W, y, st = session_windows(s, cfg, rng)
        except ValueError as e:
            print(f"[{s.name}] 跳过：{e}\n")
            continue
        print(f"[{q['session']}] {q['duration_s']}s  {q['fs_median']}Hz  gaps={q['gaps']} "
              f"dead={q['dead_channels']} clip={q['clipped_frac']:.4f} source={q['source']}")
        print(f"   事件数 {iv['counts']}  中位时长 {iv['median_s']}")
        print(f"   可用窗口 {st['windows']}  {st['per_class']}")
        actions = sum(v for k, v in iv["counts"].items() if k not in {"rest", "other"})
        print(f"   动作段数={actions}  other窗={st['per_class'].get('other', 0)}")
        gs = st.get("guided") or {}
        for key, target in (("edited_before_s", refined_before), ("edited_after_s", refined_after)):
            for cls, values in gs.get(key, {}).items():
                target.setdefault(cls, []).extend(values)
        if q["fs_median"] and abs(q["fs_median"] - fs) > fs * 0.05:
            print(f"   ⚠ 采样率与配置不符（{q['fs_median']} vs {fs}）")
        if q["gaps"]:
            print(f"   ⚠ 有 {q['gaps']} 处时间间断，最长 {q['longest_gap_s']}s（窗口会跨断点丢弃）")
        for c in ("rest",):
            if st["per_class"].get(c, 0) == 0:
                print("   ⚠ 没有 rest 标签区间：负样本会缺失，请按采集协议补标 rest")
        print()

    if refined_before:
        print("人工动作区间收紧前后中位时长（所有 edited session 合并，秒）：")
        for cls in sorted(refined_before):
            print(f"  {cls}: {np.median(refined_before[cls]):.3f} -> "
                  f"{np.median(refined_after[cls]):.3f}  n={len(refined_before[cls])}")
    splits = assign_splits(sessions, a.n_test, a.n_val)
    print("划分：" + "  ".join(f"{k}={v}" for k, v in splits.items()))
    if a.splits_out:
        Path(a.splits_out).write_text(json.dumps(splits, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {a.splits_out}")


if __name__ == "__main__":
    main()
