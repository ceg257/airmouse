"""Read-only screening for Wave Studio schema 3. Thresholds are heuristics,
not physical calibration. Timed cues measure prompt timing, not action truth.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def _signals(path, kind, width, meta, report, errors, warnings):
    name = path.stem
    fields = [f'ch{i+1}' for i in range(width)]
    with path.open(encoding='utf-8-sig', newline='') as stream:
        header = next(csv.reader(stream), [])
        cols = [header.index(k) for k in ['segment', 'timeline_s', 'host_monotonic_ns', *fields]]
        if not stream.readline():
            if kind == '16' or meta.get('samples', {}).get(kind):
                errors.append(f'{name} 没有样本')
            else:
                warnings.append('IMU 没有样本')
            return
        stream.seek(0)
        data = np.loadtxt(stream, delimiter=',', skiprows=1, usecols=cols, ndmin=2, comments=None)
    if not np.isfinite(data).all():
        raise ValueError('存在非有限数值')
    seg, timeline, host = data[:, :3].T
    x = data[:, 3:]
    if x.min() < -32768 or x.max() > 32767 or np.any(x != np.trunc(x)):
        raise ValueError('通道值超出 int16 或有小数')
    expected = meta.get('samples', {}).get(kind)
    if expected is not None and len(x) != expected:
        errors.append(f'{name} 样本数 {len(x)}，元数据记录 {expected}')
    dt = np.diff(timeline)
    dh = np.diff(host) / 1e9
    changes = np.diff(seg) != 0
    if (dt <= 0).any() or (dh < 0).any():
        errors.append(f'{name} 时间戳倒退或采样时间重复')
    gaps = int(np.count_nonzero(changes | (dt > .1) | (dh >= 1)))
    if gaps:
        warnings.append(f'{name} 疑似断连或采样中断 {gaps} 处')
    std = x.std(axis=0)
    median = np.median(std)
    channels = {}
    report[name] = dict(samples=len(x), gaps=gaps, segment_changes=int(changes.sum()),
                        max_interval_s=float(dt.max(initial=0)), channels=channels)
    for field, values, sd in zip(fields, x.T, std):
        # Signed int16 endpoints only. A sensor may clip before these rails.
        clipped = float(np.mean((values == -32768) | (values == 32767)))
        channels[field] = dict(min=int(values.min()), max=int(values.max()),
                               std=float(sd), saturation_fraction=clipped)
        if kind == '16':
            edges = np.r_[0, np.flatnonzero(np.diff(values)) + 1, len(values)]
            longest = int(np.diff(edges).max())
            channels[field]['constant_samples'] = longest
            if sd != 0 and longest >= .5 * float(meta.get('rates_hz', {}).get('16', 500)):
                warnings.append(f'{name} {field} 局部恒定 {longest} 个样本')
        if sd == 0:
            (errors if kind == '16' else warnings).append(f'{name} {field} 全程恒定')
        elif kind == '16' and median and (sd < median / 20 or sd > median * 20):
            warnings.append(f'{name} {field} 波动与其他通道相差超过 20 倍')
        if clipped >= .001:
            (errors if clipped >= .05 else warnings).append(
                f'{name} {field} 饱和占比 {clipped:.2%}')


def _events(path, meta, report, errors, warnings):
    plan = meta.get('planned_order')
    pending = None
    pairs, done = [], []
    phases = defaultdict(list)
    invalid = set()
    guided = space = ended = False
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        if not {'event', 'label', 'segment', 'timeline_s'} <= set(rows.fieldnames or []):
            raise ValueError('缺少事件、标签、分段或时间列')
        for row in rows:
            event, label = row['event'], row['label']
            t = float(row['timeline_s'])
            if not math.isfinite(t):
                raise ValueError(f'第 {rows.line_num} 行时间无效')
            seg = row['segment']
            if event == 'start':
                if pending:
                    errors.append(f'{pending[0]} 缺少结束标签')
                pending = label, seg, t
            elif event in ('end', 'auto_end', 'interrupted'):
                if not label or not pending or pending[:2] != (label, seg) or t <= pending[2]:
                    errors.append(f'第 {rows.line_num} 行标签起止不配对、跨段或时间无效')
                else:
                    pairs.append(label)
                pending = None
            elif event.startswith(('guide_', 'capture_', 'space_')):
                guided = True
                space |= event.startswith('space_')
                kind = event.split('_', 1)[1]
                if kind == 'session_start':
                    if not space:
                        plan = json.loads(label)['order']
                    continue
                payload = json.loads(label)
                if kind == 'session_end':
                    ended = True
                    if payload.get('reason') != 'completed':
                        warnings.append('引导提前结束')
                    continue
                key = (payload['trial'], payload['attempt'], payload['action'])
                if kind == 'trial_invalid':
                    invalid.add(key)
                elif kind == 'cue_painted':
                    phases[key].append((payload['phase'], t, seg))
                elif kind == 'trial_complete':
                    done.append((key, t, seg))
    if pending:
        errors.append(f'{pending[0]} 缺少结束标签')
    if guided and not ended:
        warnings.append('未记录引导结束事件')
    actions = []
    for index, (key, end, segment) in enumerate(done, 1):
        trial, _, action = key
        if key in invalid or trial != index or not action:
            errors.append(f'第 {index} 个完成事件的试次编号、有效性或动作异常')
        if not space:
            marks = phases[key]
            times = [m[1] for m in marks] + [end]
            if ([m[0] for m in marks] != [0, 1, 2] or any(m[2] != segment for m in marks)
                    or any(a >= b for a, b in zip(times, times[1:]))):
                errors.append(f'试次 {trial} 提示阶段不完整、跨段或时间异常')
        actions.append(action)
    if space and pairs != actions:
        errors.append('空格标签与完成试次的数量或顺序不符')
    if not guided:
        actions = pairs
    if guided:
        from capture_protocol import TARGETS, DISTRACTORS, REST
        allowed = set(TARGETS) | set(DISTRACTORS) | set(REST) | set(meta.get('extra_actions', {}))
        unknown = sorted(set(actions) - allowed)
        if unknown:
            warnings.append('请核对未登记的动作码 ' + ', '.join(unknown))
    if not actions:
        (errors if guided else warnings).append('没有完整试次或标签')
    if plan is not None:
        if not isinstance(plan, list) or not all(isinstance(code, str) for code in plan):
            raise ValueError('试次计划格式错误')
        if actions != plan[:len(actions)]:
            errors.append('完成动作与计划顺序不符')
        if len(actions) != len(plan):
            warnings.append(f'完成 {len(actions)} 次，计划 {len(plan)} 次')
    elif guided and len(set(Counter(actions).values())) > 1:
        warnings.append('各动作完成次数不一致，原文件缺少试次计划')
    report['trials'] = dict(completed=len(actions), counts=dict(Counter(actions)),
                            planned=len(plan) if plan is not None else None,
                            pairs=len(pairs), invalid_attempts=len(invalid))


def audit(folder):
    folder = Path(folder)
    report, errors, warnings = {}, [], []
    meta = {}
    try:
        obj = json.loads((folder / 'metadata.json').read_text(encoding='utf-8-sig'))
        if not isinstance(obj, dict):
            raise ValueError('应为 JSON 对象')
        meta = obj
        if meta.get('complete') is not True or meta.get('error'):
            errors.append('录制未完整写入 ' + str(meta.get('error') or ''))
        if meta.get('source') == 'SIMULATED':
            warnings.append('模拟数据不可用于训练')
    except (OSError, ValueError) as exc:
        errors.append(f'metadata.json 读取失败 {exc}')
    for filename, check, args in [('emg.csv', _signals, ('16', 9)),
                                  ('imu.csv', _signals, ('17', 6)),
                                  ('events.csv', _events, ())]:
        try:
            check(folder / filename, *args, meta, report, errors, warnings)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
            errors.append(f'{filename} 读取失败 {exc}')
    report.update(status='FAIL' if errors else 'REVIEW' if warnings else 'PASS',
                  issues=errors + warnings)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(audit(parser.parse_args().folder), ensure_ascii=False, indent=2, allow_nan=False))
