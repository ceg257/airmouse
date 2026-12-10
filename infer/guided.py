"""guided.py — 把「引导采集（guided_capture）」的事件流转成训练/评估用的动作区间

采集工具 `guided_capture.py` 的协议（已在其源码里核对）：
  * 一个 trial = 3 个相，每相持续 `durations=[准备, 执行, 放松]` 秒（默认 2/2/3）：
        phase 0 「准备：<action>」 → phase 1 「执行一次：<action>」 → phase 2 「放松」
  * 每相开始前写 `guide_cue_requested`，界面真正画出来后写 `guide_cue_painted`
    （两者的差就是 UI 延迟，几毫秒到几十毫秒）；
  * 相结束时按 deadline 切下一相；3 相走完写 `guide_trial_complete`；
  * 中途暂停/丢流写 `guide_trial_invalid`（这次尝试作废，必须丢弃）；
  * `label` 列是 **JSON**（trial/attempt/action/phase/review…），不是类名。

**提示时间 ≠ 动作起点**（工具自己的窗口标题就这么写）。所以本模块不直接拿相边界当标签，
而是：相位给出搜索窗，肌电包络给出真正的动作起止点。

  · 动作区间 = [包络起点 - pre_s, 包络终点 + post_s]
  · rest 区间 = 相位 0 的安静段（避开"准备期已经开始动"的边缘）＋ 动作结束后足够远的放松段
  · 相位 2 开头**不能**当 rest：实测放松相的肌电仍有 ~5 倍基线（手臂还在回位），
    直接标成 rest 会让模型把动作尾巴学成静息 → 一次动作触发两次。

所有阈值在 config.labels.guided 里，默认值来自 2026-11-23 第一批数据（20 session × 20 trial）。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from common import EMG_COLS


# ----------------------------------------------------------------------------- 事件解析
def read_events(session: Path) -> list[dict]:
    path = session / "events.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def is_guided(session: Path) -> bool:
    """看第一条事件的 label 是不是 JSON —— 引导模式的标志。"""
    for e in read_events(session)[:1]:
        return (e.get("label") or "").lstrip().startswith("{")
    return False


def parse_trials(session: Path) -> list[dict]:
    """→ [{trial, attempt, action, p0, p1, p2, end, seg, invalid}]，p* 为相位开始时间(s)。"""
    phases: dict[tuple, dict] = {}
    done: dict[tuple, dict] = {}
    invalid: set[tuple] = set()
    for e in read_events(session):
        kind = e.get("event", "")
        if not kind.startswith("guide_"):
            continue
        try:
            j = json.loads(e["label"])
        except (ValueError, KeyError):
            continue
        key = (int(j.get("trial", 0)), int(j.get("attempt", 1)))
        t = float(e["timeline_s"])
        if kind == "guide_cue_painted":
            phases.setdefault(key, {})[int(j.get("phase", 0))] = t
        elif kind == "guide_trial_complete":
            done[key] = {"end": t, "action": j.get("action")}
            phases.setdefault(key, {})["seg"] = int(e["segment"])
        elif kind == "guide_trial_invalid":
            invalid.add(key)

    trials = []
    for key, rec in done.items():
        ph = phases.get(key, {})
        if len([k for k in ph if isinstance(k, int)]) < 3:
            continue
        trials.append({
            "trial": key[0], "attempt": key[1], "action": rec["action"],
            "p0": ph[0], "p1": ph[1], "p2": ph[2], "end": rec["end"],
            "seg": ph.get("seg", 1), "invalid": key in invalid,
        })
    trials.sort(key=lambda d: d["p1"])
    return trials


# ----------------------------------------------------------------------------- 包络
def channel_envelope(x: np.ndarray, fs: int, win_ms: float = 25.0) -> np.ndarray:
    """每通道的 25 ms 平滑 |x| 包络，形状 (T, C)，**未归一化**。"""
    w = max(1, int(round(fs * win_ms / 1000.0)))
    k = np.ones(w, np.float32) / w
    x = np.asarray(x, dtype=np.float32)
    return np.stack([np.convolve(np.abs(x[:, c]), k, mode="same")
                     for c in range(x.shape[1])], axis=1)


def ratio_envelope(x: np.ndarray, fs: int, win_ms: float = 25.0) -> np.ndarray:
    """旧口径：各通道 ÷ 自身 **session 中位数** 后取 max。

    缺点：通道权重由 session 决定（分层基线），trial 级基线只是在其上再除一次。
    """
    env = channel_envelope(x, fs, win_ms)
    base = np.median(env, axis=0) + 1e-6
    return (env / base).max(axis=1).astype(np.float32)


def trial_contrast_envelope(x: np.ndarray, t: np.ndarray, fs: int, trials: list[dict], g: dict,
                            base_r: np.ndarray) -> np.ndarray:
    """新口径：每通道 ÷ **本 trial 准备相基线** → 融合（默认 top3 均值）。

    - 质量检查：通道基线 <2% 或 >3× 自身 session 中位数 → 该通道本 trial 不参与融合；
      有效通道 <3 个、或准备相整体持续用力（中位 >1.8×）→ 该 trial 退回旧口径。
    - top3 均值而非 max：per-channel 归一后 max 会被最吵的通道支配
      （实测静息越界 p99 在 2× 时 39.9%，top3 为 19.6%）。
    - trial 之外的帧保留旧口径的值（用于 rest / other 判定）。
    """
    env = channel_envelope(x, fs, float(g.get("envelope_ms", 25.0)))
    sess_med = np.median(env, axis=0) + 1e-6
    r = base_r.copy()
    lo = float(g.get("base_lo_frac", 0.02))
    hi = float(g.get("base_hi_ratio", 3.0))
    effort = float(g.get("prep_effort_ratio", 1.8))
    top = int(g.get("envelope_top", 3))
    tail = float(g.get("hold_tail_s", 1.5))
    total = len(r)
    for tr in trials:
        if tr.get("invalid"):
            continue
        b0 = int(np.searchsorted(t, tr["p0"] + g["rest_head_s"], side="left"))
        b1 = int(np.searchsorted(t, tr["p1"] - g["rest_guard_s"], side="left"))
        if b1 - b0 < int(0.3 * fs):
            continue
        base_c = np.median(env[b0:b1], axis=0) + 1e-6
        if float(np.median(base_c / sess_med)) > effort:
            continue
        valid = (base_c >= lo * sess_med) & (base_c <= hi * sess_med)
        if valid.sum() < 3:
            continue
        i0 = int(np.searchsorted(t, tr["p1"], side="left"))
        i1 = min(total, int(np.searchsorted(t, tr["p2"] + tail, side="left")))
        if i1 - i0 < 5:
            continue
        contrast = env[i0:i1][:, valid] / base_c[valid][None, :]
        order = np.argsort(contrast, axis=1)[:, -min(top, contrast.shape[1]):]
        fused = np.take_along_axis(contrast, order, axis=1).mean(axis=1)
        r[i0:i1] = fused.astype(np.float32)
    return r


def ac_envelope(x: np.ndarray, fs: int, win_ms: float = 25.0,
                hp_ms: float = 500.0) -> np.ndarray:
    """去直流后的包络：先减滑动均值（默认 500 ms）去 DC/慢漂移，再 25 ms 平滑 |·|。

    与 channel_envelope 的区别：channel_envelope 用 |x|，在通道 DC 偏移（可达数千
    counts）远大于 AC 幅度（数百）时，env/base 比值被 DC 主导，AC 变化几乎不可见。

    边缘用 edge padding：`same` 的零填充会在首尾制造假 AC（审核 R 指出）。
    """
    w = max(2, int(round(fs * hp_ms / 1000.0)))
    k = np.ones(w, np.float32) / w
    x = np.asarray(x, dtype=np.float32)
    pad = w // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    hp = np.stack([xp[:, c] - np.convolve(xp[:, c], k, mode="same")
                   for c in range(x.shape[1])], axis=1)[pad:pad + len(x)]
    return channel_envelope(hp, fs, win_ms)


def rise_score_ac(x: np.ndarray, fs: int, win_ms: float = 25.0,
                  hp_ms: float = 500.0, floor_ratio: float = 0.05) -> np.ndarray:
    """多通道"大部分通道同时偏离静息"的 AC 打分（通道中位数）。

    score(t) = median_c max(0, ac_env_c(t) / base_c - 1)，base_c = 该 session 各通道
    AC 包络中位数。与 rise_score 的区别：用去 DC 的 AC 包络 + 通道中位数，
    避免单个通道或 DC 偏移主导。
    """
    env = ac_envelope(x, fs, win_ms, hp_ms)
    base = np.median(env, axis=0)
    # 坏通道/极小基线保护：低于 session 中位基线的 floor_ratio 倍时抬到该下限，
    # 避免 base≈0 时比值爆炸（审核发现 ch2 base 0.016 counts → 35 万倍）。
    floor = max(1e-6, float(floor_ratio) * float(np.median(base)))
    base = np.maximum(base, floor)
    return np.maximum(0.0, np.median(env / base[None, :] - 1.0, axis=1)).astype(np.float32)


def rise_score(x: np.ndarray, fs: int, win_ms: float = 25.0) -> np.ndarray:
    """多通道"相对自身静息的偏离"平均分，对应人眼判读的"波形整体开始往上走"。

    score(t) = mean_c max(0, env_c(t) / base_c - 1)，base_c = 该 session 各通道中位数。
    与旧口径（max_c env_c/base_c）的区别：旧口径由最响的单个通道决定，
    这个看的是"多个通道一起偏离"的总体程度。
    """
    env = channel_envelope(x, fs, win_ms)
    base = np.median(env, axis=0) + 1e-6
    return np.maximum(0.0, env / base[None, :] - 1.0).mean(axis=1).astype(np.float32)


def rise_interval(score: np.ndarray, t: np.ndarray, a: float, b: float,
                  on_s: float, off_s: float, sustain_s: float,
                  fs: int, on_ratio: float = 0.0,
                  off_ratio: float = 0.0,
                  peak_a: float | None = None,
                  peak_b: float | None = None) -> tuple[float, float] | None:
    """在 [a,b] 内找"持续上升的起点"到"最后一次回落"。

    onset：score 连续 ≥ on_thr 达到 sustain_s 的第一帧；
    offset：onset 之后 score 最后一次 ≥ off_thr 的帧。

    on_thr / off_thr 默认用绝对阈值（on_s / off_s）；若给了 on_ratio/off_ratio>0，
    则改成 **相对本 trial score 峰值** 的比例（绝对阈值仍作为下限）。
    跨批实测：绝对阈值会让 A 批（峰值 2.74）标签比 B 批（2.42）长一倍（middle ×2.11）；
    改成 0.15/0.40×峰值后 A/B 比值回到 0.99~1.32。

    peak_a / peak_b：**峰值只在执行相内取**。放松相常有尖锐回位脉冲，若让它当峰值，
    相对阈值被抬高，会把真实的保持段整段截掉（实测 wear05 有 trial 被截到 0.29 s）。
    """
    if peak_a is not None and peak_b is not None and peak_b > peak_a:
        pa = int(np.searchsorted(t, peak_a, side="left"))
        pb = int(np.searchsorted(t, peak_b, side="left"))
        if pb - pa >= 2:
            pk = float(score[pa:pb].max())
        else:
            pk = float(score[max(0, int(np.searchsorted(t, a, side="left"))):
                              int(np.searchsorted(t, b, side="right"))].max())
    else:
        pk = float(score[max(0, int(np.searchsorted(t, a, side="left"))):
                          int(np.searchsorted(t, b, side="right"))].max())
    i0 = int(np.searchsorted(t, a, side="left"))
    i1 = int(np.searchsorted(t, b, side="right"))
    if i1 - i0 < 3:
        return None
    seg = score[i0:i1]
    on_thr = max(on_s, on_ratio * pk) if on_ratio > 0 else on_s
    off_thr = max(off_s, off_ratio * pk) if off_ratio > 0 else off_s
    need = max(1, int(round(sustain_s * fs)))
    on = None
    run = 0
    for j, v in enumerate(seg):
        if v >= on_thr:
            run += 1
            if run >= need:
                on = j - need + 1
                break
        else:
            run = 0
    if on is None:
        return None
    tail = np.flatnonzero(seg[on:] >= off_thr)
    if not len(tail):
        return None
    off = on + int(tail[-1])
    return float(t[i0 + on]), float(t[i0 + off]) + 1.0 / fs


def _drop_overlapping_rest(intervals: list[dict]) -> list[dict]:
    """rest 区间不能和任何动作区间重叠（标签变长后 rest 可能被挤到动作里）。"""
    acts = [iv for iv in intervals if iv["label"] not in ("rest", "other")]
    out = []
    for iv in intervals:
        if iv["label"] == "rest":
            t0, t1 = iv["t0"], iv["t1"]
            for a in acts:
                if min(t1, a["t1"]) - max(t0, a["t0"]) > 0.05:
                    t0 = t1 = None
                    break
            if t0 is None:
                continue
        out.append(iv)
    return out


def _runs(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """把布尔序列切成连续段，间隔 <= max_gap 的段合并。"""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(idx) - 1]
    return [(int(idx[a]), int(idx[b]) + 1) for a, b in zip(starts, ends)]


def find_burst(r: np.ndarray, fs: int, i0: int, i1: int, g: dict, base: float) -> dict | None:
    """在相位窗口内定位动作：以包络峰值为锚点，阈值按峰值相对化。

    为什么不用固定阈值切段：实测动作有两类形态 ——
      tap（食指/中指单击）约 0.2~0.3 s 的瞬态，峰值 9~13 倍基线；
      hold（clutch_thumb_ring、pinch）持续 1 s 以上，峰值只 4~6 倍基线。
    固定阈值 4 会漏掉一半 pinch（52% 可检出），而固定短窗又会截断 hold。
    所以：峰值位置始终可信 → 用它当锚点；动作区间 = 峰值前的 pre 加上
    （若超过相对阈值的连续段比 post 更长，就延伸到该段末尾），上限 max_action。

    `base` 必须是**该 trial 准备相的静息基线**，不能用执行窗内部的中位数：
    hold 型动作会把执行窗中位数一起抬起来，用它做分母会让对比度≈1，反被误删。
    """
    seg = r[i0:i1].astype(np.float32)
    if len(seg) < 2:
        return None
    peak = float(seg.max())
    if peak < float(g["min_peak"]) or peak / max(base, 1e-6) < float(g["min_contrast"]):
        return None                      # 这一轮没做出可辨识的动作（或整段都在紧张态）

    ip = int(np.argmax(seg))
    thr = max(float(g["threshold_floor"]), float(g["threshold_frac"]) * peak)
    gap = int(round(g["merge_gap_ms"] / 1000.0 * fs))
    runs = _runs(seg > thr, gap)
    run = next((ab for ab in runs if ab[0] <= ip < ab[1]), (ip, ip + 1))

    min_len = int(round(g["min_burst_ms"] / 1000.0 * fs))
    if run[1] - run[0] < min_len:
        run = (max(ip - min_len // 3, 0), min(ip + min_len, len(seg)))

    return {"i_peak": i0 + ip, "i_on": i0 + run[0], "i_off": i0 + run[1],
            "peak": peak, "base": base}


# ----------------------------------------------------------------------------- 区间生成
def read_edited(session: Path) -> list[dict]:
    """读 `events.edited.csv`（采集工具里手工改过的标签，**人工真值优先**）。

    格式：label,start_timeline_s,end_timeline_s,source,edited_unix_ns，
    时间是相对首条 EMG 的秒数（replay_labels 写盘时就是这样）。
    """
    path = session / "events.edited.csv"
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                out.append({"label": row["label"].strip(),
                            "t0": float(row["start_timeline_s"]),
                            "t1": float(row["end_timeline_s"]),
                            "src": "edited"})
            except (KeyError, ValueError):
                continue
    return [r for r in out if r["label"] and r["t1"] > r["t0"]]


def refine_from_peak(a: float, b: float, t: np.ndarray, r: np.ndarray, fs: int,
                     threshold: float, pad: float, merge_gap: float = 0.06) -> tuple[float, float]:
    """峰值锚定 + 阈值扩展：先在 [a,b] 里找峰值，再向两侧扩到低于阈值处。

    与 refine_edited 的区别：后者取"最长连续段"，当归一化方式改变、
    活动沿时间的相对对比度变化时，可能选到移动/回位段而不是动作本身
    （实测 trial 口径下有 11% 的标签被挪位）。峰值锚定不会改选段。
    """
    i0 = int(np.searchsorted(t, a, side="left"))
    i1 = int(np.searchsorted(t, b, side="right"))
    if i1 - i0 < 3:
        return a, b
    seg = r[i0:i1]
    ip = int(np.argmax(seg))
    if seg[ip] < threshold:
        return a, b                      # 没有达到阈值：信任原区间
    gap = max(1, int(round(merge_gap * fs)))
    # 向左
    left = ip
    j, quiet = ip, 0
    while j > 0:
        j -= 1
        if seg[j] >= threshold:
            left, quiet = j, 0
        else:
            quiet += 1
            if quiet > gap:
                break
    # 向右
    right = ip
    j, quiet = ip, 0
    while j + 1 < len(seg):
        j += 1
        if seg[j] >= threshold:
            right, quiet = j, 0
        else:
            quiet += 1
            if quiet > gap:
                break
    return (max(a, float(t[i0 + left]) - pad),
            min(b, float(t[i0 + right]) + 1.0 / fs + pad))


def refine_edited(a: float, b: float, t: np.ndarray, r: np.ndarray,
                  fs: int, threshold: float, pad: float,
                  merge_gap: float = 0.15) -> tuple[float, float]:
    """合并短间隔后保留最长活动段，两端加 pad；无活动则信任人工。"""
    i0 = int(np.searchsorted(t, a, side="left"))
    i1 = int(np.searchsorted(t, b, side="right"))
    runs = _runs(r[i0:i1] >= threshold, max(1, int(round(merge_gap * fs))))
    if not runs:
        return a, b
    start, end = max(runs, key=lambda ab: ab[1] - ab[0])
    return (max(a, float(t[i0 + start]) - pad),
            min(b, float(t[i0 + end - 1]) + 1.0 / fs + pad))


def parse_capture_trials(session: Path) -> list[dict]:
    """解析 capture_* 命名空间的 session（rest / distractor / background）。"""
    import csv as _csv
    import json as _json
    path = session / "events.csv"
    if not path.exists():
        return []
    rows = list(_csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    start = next((r for r in rows if r["event"].endswith("session_start")), None)
    if start is None or not start["event"].startswith("capture_"):
        return []
    try:
        meta = _json.loads(start["label"])
    except ValueError:
        return []
    phases: dict[tuple, dict] = {}
    completes: dict[tuple, float] = {}
    for r in rows:
        ev = r["event"]
        if ev.endswith("cue_requested"):
            try:
                j = _json.loads(r["label"])
            except ValueError:
                continue
            phases[(j.get("trial"), j.get("attempt", 1), j.get("phase"))] = dict(
                t=float(r["timeline_s"]), action=j.get("action"))
        elif ev.endswith("trial_complete"):
            try:
                j = _json.loads(r["label"])
            except ValueError:
                continue
            completes[(j.get("trial"), j.get("attempt", 1))] = float(r["timeline_s"])
    seg = int(start.get("segment") or 1)
    trials = []
    for (trial, attempt, phase), info in sorted(phases.items()):
        if phase != 0:
            continue
        p0 = info["t"]
        p1 = phases.get((trial, attempt, 1), {}).get("t")
        p2 = phases.get((trial, attempt, 2), {}).get("t")
        if p1 is None or p2 is None:
            continue
        end = completes.get((trial, attempt), p2 + 1.0)
        trials.append(dict(trial=trial, attempt=attempt, action=info["action"],
                           p0=p0, p1=p1, p2=p2, end=end, seg=seg, invalid=False,
                           capture_mode=meta.get("capture_mode")))
    return trials


def capture_intervals(session: Path, cfg: dict) -> tuple[list[dict], dict] | None:
    """capture session → rest/other 区间；黑名单标签（如 other_finger_adjust）不产生区间。"""
    trials = parse_capture_trials(session)
    if not trials:
        return None
    label_map = cfg["label_to_class"]
    mode = trials[0].get("capture_mode")
    skip = set(cfg.get("labels", {}).get("capture_skip_actions", []))
    out = []
    for tr in trials:
        if tr["action"] in skip:
            continue
        cls = label_map.get(tr["action"], tr["action"])
        if cls not in ("rest", "other"):
            continue
        out.append(dict(label=cls, seg=tr["seg"], t0=float(tr["p1"]), t1=float(tr["p2"]),
                        src="capture"))
    stats = dict(source="capture", capture_mode=mode, trials=len(trials),
                 per_class={}, windows=0)
    return out, stats


def intervals(session: Path, cfg: dict, x: np.ndarray | None = None,
              t: np.ndarray | None = None,
              segments: np.ndarray | None = None) -> tuple[list[dict], dict]:
    """→ (intervals, stats)。intervals 与 dataset.read_intervals 同构：
    {label, seg, t0, t1, src}。src 记录来源，方便以后人工复核。
    """
    from dataset import read_emg, read_manual_intervals

    fs = cfg["device"]["emg_hz"]
    g = cfg["labels"]["guided"]
    label_map = cfg["label_to_class"]
    ignore = set(cfg["ignore_labels"])
    trials = parse_trials(session)
    if not trials:
        cap = capture_intervals(session, cfg)
        if cap is not None:
            return cap
    if x is None or t is None:
        t, x, segments = read_emg(session, cfg)

    r = ratio_envelope(x, fs, g["envelope_ms"])
    if str(g.get("envelope_mode", "session")) == "trial_channel":
        r = trial_contrast_envelope(x, t, fs, trials, g, r)
    lc = cfg.get("labels", {})
    # 新标签规则：多通道平均偏离的上升沿
    label_rule = str(g.get("label_rule", "threshold"))
    rise = None
    if label_rule == "rise_excursion":
        mode = str(g.get("rise_score_mode", "dc"))
        if mode == "ac_median":
            rise = rise_score_ac(x, fs, g["envelope_ms"],
                                 float(g.get("rise_score_hp_ms", 500.0)),
                                 float(g.get("ac_base_floor_ratio", 0.05)))
        else:
            rise = rise_score(x, fs, g["envelope_ms"])
        rise_on = float(g.get("rise_on", 0.3))
        rise_off = float(g.get("rise_off", 0.2))
        rise_sustain = float(g.get("rise_sustain_s", 0.10))
        rise_on_ratio = float(g.get("rise_on_ratio", 0.0))
        rise_off_ratio = float(g.get("rise_off_ratio", 0.0))
    out, stats = [], {"trials": 0, "burst_found": 0, "burst_missing": 0,
                      "invalid_skipped": 0, "rise_ok": 0, "durations": [], "latency": [],
                      "peaks": [], "contrast": []}

    def at(sec):
        return int(np.searchsorted(t, sec, side="left"))

    def _apply_pinch_cover_release(items: list[dict]) -> None:
        """pinch 标签覆盖到回位结束（就地修改 items）。

        动机：同伴捏合保持可达 2~3 s，回位峰落在提示相位 p2+1.5 s 之外时旧规则
        覆盖不到，造成"有时含回位、有时不含"。这里用信号自身定位动作结束：
        窗口延伸到 p1+tail（夹在下一 trial -0.8 s 内），终点取最后一个明显活动帧。
        """
        if rise is None or not bool(g.get("pinch_cover_release", False)):
            return
        pc = "pinch"
        valid = [tr for tr in trials if not tr.get("invalid")]
        trs = [tr for tr in valid if label_map.get(tr["action"], tr["action"]) == pc]
        if not trs:
            return
        starts = [float(tr["p1"]) for tr in valid]
        tail = float(g.get("pinch_release_tail_s", 4.0))
        sustain = float(g.get("rise_sustain_s", 0.10))
        on_ratio = float(g.get("rise_on_ratio", 0.15))
        off_ratio = float(g.get("pinch_off_ratio", 0.12))
        need = max(1, int(round(sustain * fs)))
        for tr in trs:
            nxt = min([x for x in starts if x > tr["p1"] + 1.0], default=tr["p2"] + tail + 2.0)
            w0 = max(float(t[0]), float(tr["p1"]) - 0.2)
            w1 = min(float(tr["p1"]) + tail, nxt - 0.8, float(t[-1]))
            if w1 - w0 < 0.3:
                continue
            i0, i1 = at(w0), at(w1)
            seg = np.asarray(rise[i0:i1], dtype=np.float64) if hasattr(i1, "__index__") else rise[i0:i1]
            if len(seg) < int(0.2 * fs):
                continue
            pk = float(seg.max())
            if pk <= 0:
                continue
            on_thr = max(float(g.get("rise_on", 0.3)), on_ratio * pk)
            off_thr = max(0.10, off_ratio * pk)
            run, onset = 0, None
            for j, v in enumerate(seg):
                if v >= on_thr:
                    run += 1
                    if run >= need:
                        onset = j - need + 1
                        break
                else:
                    run = 0
            if onset is None:
                continue
            above = np.flatnonzero(seg[onset:] >= off_thr)
            if not len(above):
                continue
            end = onset + int(above[-1])
            a, b = float(t[i0 + onset]), float(t[i0 + end])
            if b - a < 0.10:
                continue
            cand = [iv for iv in items
                    if iv["label"] == pc and (tr["p1"] - 0.5) <= iv["t0"] <= (tr["p2"] + 2.5)]
            if cand:
                iv = min(cand, key=lambda z: abs(float(z["t0"]) - float(tr["p1"])))
                iv["t0"], iv["t1"], iv["src"] = a, b, "pinch_cover_release"
            else:
                items.append({"label": pc, "seg": tr["seg"], "t0": a, "t1": b,
                              "src": "pinch_cover_release"})
        items.sort(key=lambda iv: (iv["t0"], iv["t1"]))

    def _add_rest(tr: dict, action_end: float | None = None) -> None:
        """生成该 trial 的 rest ①（准备相）/ rest ②（动作后的放松段）。

        必须独立于动作区间的生成方式调用——之前 rise 分支 `continue` 跳过了它，
        导致 A 批 rest 窗从 32423 掉到 3706（12/20 session rest=0）。
        """
        r0 = tr["p0"] + float(g["rest_head_s"])
        r1 = tr["p1"] - float(g["rest_guard_s"])
        if r1 - r0 >= 0.4:
            out.append({"label": "rest", "seg": tr["seg"], "t0": r0, "t1": r1, "src": "guided"})
        if action_end is not None:
            s0 = action_end + float(g["rest_tail_gap_s"])
            if tr["p2"] - s0 >= 0.4:
                out.append({"label": "rest", "seg": tr["seg"], "t0": s0, "t1": tr["end"],
                            "src": "guided"})

    # 人工区间优先，包络仅在人工搜索窗内收紧边界。
    edited = read_edited(session)
    if edited:
        if segments is None:
            _, _, segments = read_emg(session, cfg)
        origin = float(t[0])
        lc = cfg.get("labels", {})
        refine = lc.get("edited_refine", True)
        base = float(np.median(r))
        threshold = float(lc.get("refine_ratio", 1.5)) * base
        hold_classes = set(g.get("hold_classes", ["pinch", "clutch_thumb_ring"]))
        pad = float(lc.get("refine_pad_s", 0.15))
        merge_gap = float(lc.get("refine_merge_gap_s", 0.15))
        # 数据驱动的 tap 活动段：阈值 2×准备相基线、合并 60 ms、两端留 0.1 s
        tap_activity = bool(g.get("tap_activity", True))
        tap_ratio = float(g.get("tap_ratio", 2.0))
        tap_pad = float(g.get("tap_pad_s", 0.10))
        tap_merge = float(g.get("tap_merge_gap_s", 0.06))
        # 每 trial 的准备相基线（hold 与 tap 统一用它，不再用 session 中位数）
        trial_info = []
        for tr0 in trials:
            if tr0.get("invalid"):
                continue
            c0 = label_map.get(tr0["action"], tr0["action"])
            q0 = int(np.searchsorted(t, tr0["p0"] + float(g["rest_head_s"])))
            q1 = int(np.searchsorted(t, tr0["p1"] - float(g["rest_guard_s"])))
            bt = float(np.median(r[q0:q1])) if q1 - q0 > int(0.3 * fs) else float(np.median(r))
            trial_info.append((c0, float(tr0["p1"]), float(tr0["p2"]), bt))  # (cls, p1, p2, base)

        def _refine(a0, b0, thr, pad0, gap0):
            if str(g.get("envelope_mode", "session")) == "trial_channel":
                return refine_from_peak(a0, b0, t, r, fs, thr, pad0, gap0)
            return refine_edited(a0, b0, t, r, fs, thr, pad0, gap0)

        def trial_base_for(c, a0):
            cands = [(abs(p1 - a0), bt) for (cc, p1, _, bt) in trial_info if cc == c]
            return min(cands)[1] if cands else float(np.median(r))

        stats["edited_before_s"], stats["edited_after_s"] = {}, {}
        for e in edited:
            cls = label_map.get(e["label"], e["label"])
            if cls in ignore:
                continue
            a, b = origin + e["t0"], origin + e["t1"]
            before = b - a
            if refine and cls not in {"rest", "other"} and rise is not None:
                p_cands = [(abs(p1 - a), p1, p2) for (cc, p1, p2, _bt) in trial_info if cc == cls]
                if p_cands:
                    _, pk_a, pk_b = min(p_cands)
                else:
                    pk_a, pk_b = a, b
                # 搜索窗与自动路径统一：执行相 + 尾部；不再用人工窗 [a,b]（会被硬截）
                search_a = min(a, pk_a)
                search_b = pk_b + float(g.get("hold_tail_s", 1.5))
                _off = float(g.get("pinch_off_ratio", rise_off_ratio)) if cls == "pinch" else rise_off_ratio
                rv = rise_interval(rise, t, search_a, search_b, rise_on, rise_off, rise_sustain, fs,
                                   rise_on_ratio, _off, pk_a, pk_b)
                if rv is not None and rv[1] - rv[0] >= 0.10:
                    # 端点保护（与自动路径同口径）：起点不早于执行相 0.2 s，终点不越过 p2+类上限
                    _hold = cls in set(g.get("hold_classes", ["pinch", "clutch_thumb_ring"]))
                    _limit = float(g.get("max_hold_s", 1.6)) if _hold else float(g.get("max_tap_s", 0.8))
                    a, b = max(rv[0], pk_a - 0.2), min(rv[1], pk_b + _limit)
                    if b - a < 0.10:
                        continue
                else:
                    a, b = refine_edited(a, b, t, r, fs, float(g["hold_ratio"]) * trial_base_for(cls, a),
                                         pad, merge_gap)
            elif refine and cls not in {"rest", "other"}:
                tb = trial_base_for(cls, a)
                if cls in hold_classes:
                    # hold 长而弱：永远用"活动段延伸"，峰值对称扩展会截掉持续尾巴，
                    # 实测会把 pinch 窗口的 16% 推给 other 类，导致 pinch 事件被切断。
                    a, b = refine_edited(a, b, t, r, fs, float(g["hold_ratio"]) * tb, pad, merge_gap)
                elif tap_activity:
                    a, b = _refine(a, b, tap_ratio * tb, tap_pad, tap_merge)
                else:
                    i0 = int(np.searchsorted(t, a, side="left"))
                    i1 = int(np.searchsorted(t, b, side="right"))
                    burst = find_burst(r, fs, i0, i1, g, base)
                    if burst is not None:
                        peak = float(t[burst["i_peak"]])
                        a, b = (max(a, peak - float(g["pre_s"])),
                                min(b, peak + float(g["post_s"])))
            # 人工 CSV 没有 segment 列；按 EMG 时间归属并在 segment 边界切开。
            j0 = min(at(a), len(t) - 1)
            j1 = min(max(at(b), j0 + 1), len(t))
            cuts = (np.flatnonzero(np.diff(segments[j0:j1]) != 0) + j0 + 1).tolist()
            starts = [a] + [float(t[j]) for j in cuts]
            ends = [float(t[j]) for j in cuts] + [b]
            for start, end, j in zip(starts, ends, [j0] + cuts):
                out.append({"label": cls, "seg": int(segments[j]),
                            "t0": start, "t1": end,
                            "src": "edited_refine" if refine else "edited"})
            if cls not in {"rest", "other"}:
                stats["trials"] += 1
                stats["edited_before_s"].setdefault(cls, []).append(before)
                stats["edited_after_s"].setdefault(cls, []).append(b - a)
                stats["durations"].append(b - a)
        stats["source"] = "edited"
        if not trials:
            # Edited action files must not erase explicitly recorded manual rest.
            # Subtract edited actions/rest so corrected actions take priority
            # and existing edited rest is not counted twice.
            for iv in read_manual_intervals(session, float(t[-1])):
                if label_map.get(iv["label"], iv["label"]) != "rest":
                    continue
                pieces = [(iv["t0"], iv["t1"])]
                for action in out:
                    if action["seg"] != iv["seg"] or action["label"] == "other":
                        continue
                    remaining = []
                    for a, b in pieces:
                        lo, hi = max(a, action["t0"]), min(b, action["t1"])
                        if hi <= lo:
                            remaining.append((a, b))
                        else:
                            if a < lo:
                                remaining.append((a, lo))
                            if hi < b:
                                remaining.append((hi, b))
                    pieces = remaining
                out.extend(dict(label="rest", seg=iv["seg"], t0=a, t1=b, src="manual_rest")
                           for a, b in pieces if b > a)
        # Window coverage uses a single interval; join touching rest pieces.
        rest_ivs = sorted((iv for iv in out if iv["label"] == "rest"),
                          key=lambda iv: (iv["seg"], iv["t0"]))
        merged_rest = []
        for iv in rest_ivs:
            if (merged_rest and merged_rest[-1]["seg"] == iv["seg"]
                    and iv["t0"] <= merged_rest[-1]["t1"] + 1e-9):
                merged_rest[-1]["t1"] = max(merged_rest[-1]["t1"], iv["t1"])
            else:
                merged_rest.append(dict(iv))
        out = [iv for iv in out if iv["label"] != "rest"] + merged_rest
        for tr in trials:
            if tr["invalid"]:
                continue
            r0 = tr["p0"] + float(g["rest_head_s"])
            r1 = tr["p1"] - float(g["rest_guard_s"])
            if r1 - r0 >= 0.4:
                out.append({"label": "rest", "seg": tr["seg"], "t0": r0, "t1": r1, "src": "edited"})
        _apply_pinch_cover_release(out)
        out = _drop_overlapping_rest(out)
        for k in ("durations", "latency", "peaks", "contrast"):
            stats[k] = [round(float(v), 3) for v in stats[k]]
        return out, stats

    for tr in trials:
        if tr["invalid"]:
            stats["invalid_skipped"] += 1
            continue
        cls = label_map.get(tr["action"], tr["action"])
        if cls in ignore:
            continue
        stats["trials"] += 1
        i0, i1 = at(tr["p1"]), at(tr["p2"])
        if rise is not None:
            _off = float(g.get("pinch_off_ratio", rise_off_ratio)) if cls == "pinch" else rise_off_ratio
            rv = rise_interval(rise, t, tr["p1"], tr["p2"] + float(g.get("hold_tail_s", 1.5)),
                               rise_on, rise_off, rise_sustain, fs,
                               rise_on_ratio, _off, tr["p1"], tr["p2"])
            if rv is not None and rv[1] - rv[0] >= 0.10:
                is_hold = cls in set(g.get("hold_classes", ["pinch", "clutch_thumb_ring"]))
                limit = float(g.get("max_hold_s", 1.6)) if is_hold else float(g.get("max_tap_s", 0.8))
                t0r, t1r = max(rv[0], tr["p1"] - 0.2), min(rv[1], tr["p2"] + limit)
                if t1r - t0r >= 0.10:
                    out.append({"label": cls, "seg": tr["seg"], "t0": t0r, "t1": t1r,
                                "src": "rise"})
                    stats["rise_ok"] = stats.get("rise_ok", 0) + 1
                    stats["durations"].append(t1r - t0r)
                    _add_rest(tr, t1r)
                continue
        # 本 trial 的静息基线：取准备相中段（避开开头与"准备末段"）
        b0, b1 = at(tr["p0"] + float(g["rest_head_s"])), at(tr["p1"] - float(g["rest_guard_s"]))
        base = float(np.median(r[b0:b1])) if b1 - b0 > int(0.3 * fs) else 1.0
        b = find_burst(r, fs, i0, i1, g, base)
        if b is None:
            stats["burst_missing"] += 1
            # 找不到动作段：整段"执行窗"视为未标注（丢弃），绝不当 rest
            continue
        stats["burst_found"] += 1

        t_peak = t[b["i_peak"]]
        t0 = max(t_peak - float(g["pre_s"]), tr["p1"])
        t1 = max(t_peak + float(g["post_s"]), t[b["i_off"]] + float(g["hold_extend_s"]))
        if g.get("hold_activity", True) and cls in set(g.get("hold_classes", ["pinch", "clutch_thumb_ring"])):
            # hold 型动作（pinch / clutch）在峰值后还会持续很久：实测标签中位 0.40 s、
            # 活动段中位 0.81 s（pinch 1.08 s），只框住前 1/3。这里把终点延到
            # "包络仍高于 hold_ratio×基线" 的最后一点（允许 120 ms 以内的小回落）。
            low = float(g["hold_ratio"]) * base
            tol = int(round(0.12 * fs))
            j = act_end = b["i_off"]
            quiet = 0
            limit = min(int(np.searchsorted(t, t_peak + float(g["max_action_s"]))), len(t) - 1)
            while j + 1 < limit:
                j += 1
                if r[j] >= low:
                    quiet = 0
                    act_end = j
                else:
                    quiet += 1
                    if quiet > tol:
                        break
            t1 = max(t1, t[act_end] + float(g["hold_extend_s"]))
        # hold 型动作会延续到放松相，允许它越过 p2（最多 0.3 s），别把长按截断
        t1 = min(t1, t_peak + float(g["max_action_s"]), tr["p2"] + 0.3)

        # 跨批次统一口径：没有人工改标的 session（第一批），hold 类也按"活动段"取，
        # 搜索窗 = 执行相 + hold_tail_s，规则与人工改标路径的 refine 完全一致。
        # 这样 A（数据集_01）的 pinch 不再走"峰值+固定前后缀"（中位 0.77 s），
        # 而是与 B（11_24 人工改标）同口径（B 实测 2.55 s，A 1.86 s，差值是真实行为差异）。
        hold_set = set(g.get("hold_classes", ["pinch", "clutch_thumb_ring"]))
        trial_mode = str(g.get("envelope_mode", "session")) == "trial_channel"

        def _refine_auto(a0, b0, thr, pad0, gap0):
            if trial_mode:
                return refine_from_peak(a0, b0, t, r, fs, thr, pad0, gap0)
            return refine_edited(a0, b0, t, r, fs, thr, pad0, gap0)

        if cls in hold_set and g.get("hold_unified_rule", True):
            tail = float(g.get("hold_tail_s", 1.5))
            span = refine_edited(tr["p1"], tr["p2"] + tail, t, r, fs,
                                 float(g["hold_ratio"]) * base,
                                 float(lc.get("refine_pad_s", 0.15)),
                                 float(lc.get("refine_merge_gap_s", 0.15)))
            if span[1] - span[0] >= 0.10:
                t0, t1 = span
        elif bool(g.get("tap_activity", True)):
            span = _refine_auto(tr["p1"], tr["p2"],
                                float(g.get("tap_ratio", 2.0)) * base,
                                float(g.get("tap_pad_s", 0.10)),
                                float(g.get("tap_merge_gap_s", 0.06)))
            if span[1] - span[0] >= 0.10:
                t0, t1 = span
        if t1 - t0 < 0.10:                      # 太短，连一个窗都装不下
            stats["burst_missing"] += 1
            stats["burst_found"] -= 1
            continue
        out.append({"label": cls, "seg": tr["seg"], "t0": t0, "t1": t1, "src": "guided"})
        stats["durations"].append(t1 - t0)
        stats["latency"].append(t_peak - tr["p1"])
        stats["peaks"].append(b["peak"])
        stats["contrast"].append(b["peak"] / b["base"])

        _add_rest(tr, max(t1, t[b["i_off"]]))

    for k in ("durations", "latency", "peaks", "contrast"):
        stats[k] = [round(float(v), 3) for v in stats[k]]
    _apply_pinch_cover_release(out)
    return out, stats
