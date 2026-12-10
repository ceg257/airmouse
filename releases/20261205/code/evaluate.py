"""evaluate.py — 事件级评估：整段录制回放 → 解码事件 → 与 labels 对齐

窗口级准确率高不代表能用。toggle 方案真正要看的三个数：
  1) 每类召回率（做了手势有没有被认出来）
  2) 每小时误触发次数（没做手势却触发了）—— 只能在这种长序列上测
  3) 触发延迟（动作起点 → 事件时间，含 200 ms 窗口本身）

    python evaluate.py --model runs/v1/model.onnx --data <recordings 根目录>
    python evaluate.py --model ... --data ... --out runs/v1/events_eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import load_config
from dataset import discover, read_intervals
from infer_realtime import Pipeline, Predictor, run_replay


def match(intervals: list[dict], events: list[dict], cfg: dict):
    """把预测事件与标签区间配对：一个区间最多配一个事件，剩下的都算误触发。

    两种口径（`eval.match_mode`）：
      * `onset`（旧）：事件必须落在参考区间**起点**附近 [t0-pre, t0+post]；
        只适合"参考起点就是动作起点"的标签（例如峰值锚定的自动标签）。
      * `overlap`（新，默认）：事件落在参考区间内、或前后容差内即算命中。
        人工编辑的区间是"整个执行相/活动段"，起点比真实动作早 ~0.4~0.8 s，
        继续用 onset 口径会系统性低估召回。
    """
    mode = str(cfg.get("eval", {}).get("match_mode", "overlap"))
    if mode not in {"onset", "overlap"}:
        raise ValueError(f"未知match_mode: {mode}")
    tol_pre = float(cfg["eval"]["match_pre_s"])
    tol_post = float(cfg["eval"]["match_post_s"])
    used = set()
    matched = []
    for iv in intervals:
        if mode == "overlap":
            lo, hi = iv["t0"] - tol_pre, iv.get("t1", iv["t0"]) + tol_post
            ok = lambda e: lo <= e["t"] <= hi
            key = lambda e: e["t"]          # 取区间内最早的事件
        else:
            ok = lambda e: -tol_pre <= e["t"] - iv["t0"] <= tol_post
            key = lambda e: abs(e["t"] - iv["t0"])
        cand = [(key(e), k) for k, e in enumerate(events)
                if k not in used and e["cls"] == iv["cls"] and ok(e)]
        if not cand:
            continue
        _, k = min(cand)
        used.add(k)
        matched.append({"cls": iv["cls"], "t_label": iv["t0"], "t_event": events[k]["t"],
                        "latency_s": round(events[k]["t"] - iv["t0"], 3),
                        "prob": events[k]["prob"]})
    false = [e for k, e in enumerate(events) if k not in used]
    return matched, false


def main() -> None:
    ap = argparse.ArgumentParser(description="事件级评估（召回 / 误触发 / 延迟）")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="录制根目录，逐个 session 评估")
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default=None, help="仅评估划分JSON中标为test的session")
    a = ap.parse_args()

    cfg = load_config(a.config)
    label_map, ignore = cfg["label_to_class"], set(cfg["ignore_labels"])
    sessions = discover(Path(a.data))
    if a.splits:
        splits = json.loads(Path(a.splits).read_text(encoding="utf-8"))
        sessions = [s for s in sessions if splits.get(s.name) == "test"]
    if not sessions:
        raise SystemExit("没有找到录制（emg.csv + events.csv）")

    report, all_lat = {}, []
    for s in sessions:
        intervals_raw = read_intervals(s, 0.0, cfg)
        ivs = []
        for iv in intervals_raw:
            cls = label_map.get(iv["label"], iv["label"])
            if cls in ignore or cls in {cfg["decision"]["rest_label"], "other"}:
                continue
            ivs.append({"cls": cls, "t0": iv["t0"], "t1": iv["t1"]})
        ivs.sort(key=lambda d: d["t0"])

        pipe = Pipeline(Predictor(a.model, cfg), cfg)
        run_replay(s, pipe, cfg, verbose=False)
        matched, false = match(ivs, pipe.events, cfg)

        dur = (pipe.t_last - pipe.t_first) if pipe.t_first is not None else 0.0
        hours = max(dur / 3600.0, 1e-6)

        per = {}
        for cls in sorted({i["cls"] for i in ivs}):
            n = sum(1 for i in ivs if i["cls"] == cls)
            hit = sum(1 for m in matched if m["cls"] == cls)
            per[cls] = {"events": n, "hit": hit, "recall": round(hit / n, 3) if n else None}
        lat = [m["latency_s"] for m in matched]
        all_lat += lat
        report[s.name] = {
            "duration_s": round(dur, 1),
            "labeled_actions": len(ivs),
            "predicted_events": len(pipe.events),
            "per_class": per,
            "false_triggers": len(false),
            "false_triggers_per_hour": round(len(false) / hours, 2),
            "latency_s": {"median": round(float(np.median(lat)), 3) if lat else None,
                          "p90": round(float(np.percentile(lat, 90)), 3) if lat else None},
            "false_detail": [{"t": e["t"], "cls": e["cls"], "prob": e["prob"]} for e in false[:50]],
            "frames": pipe.frames,
        }

        print(f"\n[{s.name}] {dur:.0f}s  {len(ivs)} 个标注动作 / {len(pipe.events)} 次触发")
        for cls, v in per.items():
            print(f"   {cls:20s} 召回 {v['hit']}/{v['events']}"
                  + (f" = {v['recall']:.2f}" if v["recall"] is not None else ""))
        print(f"   误触发 {len(false)} 次 → {report[s.name]['false_triggers_per_hour']:.1f} 次/小时")
        if lat:
            print(f"   延迟 中位 {np.median(lat)*1000:.0f} ms  p90 {np.percentile(lat, 90)*1000:.0f} ms")

    if all_lat:
        print(f"\n合计 {len(all_lat)} 个命中，延迟中位 {np.median(all_lat)*1000:.0f} ms")
    if a.out:
        Path(a.out).with_suffix(".config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告写入 {a.out}")


if __name__ == "__main__":
    main()
