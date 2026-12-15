"""Capture plans and read-only recovery of progress for a single wearing."""
import csv
import json
import re
from collections import Counter
from pathlib import Path
from capture_protocol import PRESETS

BLOCKS = {
    'click_still': ('静止单双击','target','index_click,index_double_click',30,2),
    'click_move': ('移动单双击','target','index_click,index_double_click',30,2),
    'cal_bg': ('背景校准','distractor','other_arm_move,other_wrist_turn,other_grip_adjust',1,20),
    'cal_target': ('动作校准','target','',5,2),
    'test_still': ('静止测试','target','',5,2),
    'test_move': ('移动测试','target','index_click,index_double_click',10,2),
    'test_bg': ('独立背景','distractor','other_arm_move,other_wrist_turn,other_grip_adjust,other_forearm_rotate',1,20),
}
TASKS = {
    'custom': ('自定义采集', ('target','distractor','rest')),
    'click': ('单人同佩戴单双击补采', ('click_still','click_move')),
    'multi': ('多用户采集', ('rest','cal_bg','cal_target','test_still','test_move','test_bg')),
}
TITLES = {k:v[0] for k,v in BLOCKS.items()}
TITLES.update(target='目标手势',distractor='常见干扰',rest='明确静息')
SUBJECT = re.compile(r'[A-Za-z][A-Za-z0-9]*_wear[0-9]+')

def preset(role):
    if role not in BLOCKS:
        return PRESETS[role]
    _,kind,codes,reps,duration=BLOCKS[role]
    return codes.split(',') if codes else PRESETS[kind][0],reps,(2,duration,3)

def expected(role,extra):
    codes,reps,times=preset(role)
    actions=list(codes)
    if role in ('cal_target','test_still') and extra:
        actions.append(extra.partition('=')[0])
    return Counter(actions*reps),times

def progress(root,subject,task,extra,source):
    """Prefer the latest complete take. Never pool fragments or mix participants."""
    result={}
    if task=='custom' or not SUBJECT.fullmatch(subject):
        return result
    for p in sorted(Path(root).glob(subject+'_*'),reverse=True):
        try:
            m=json.loads((p/'metadata.json').read_text(encoding='utf-8-sig'))
            role=m['block_role']
            if (m['subject_wear']!=subject or m['source']!=source or role not in TASKS[task][1]
                    or m.get('capture_task',task)!=task or result.get(role,{}).get('done')):
                continue
            wanted,times=expected(role,extra)
            if role in ('cal_target','test_still'):
                recorded=m.get('extra_actions',{})
                if recorded!=({extra.partition('=')[0]:extra.partition('=')[2].strip()} if extra else {}):
                    result[role]=dict(done=False,state='类别不符',folder=p.name)
                    continue
            q=json.loads((p/'quality.json').read_text(encoding='utf-8-sig'))
            trials=q['trials']
            with (p/'events.csv').open(encoding='utf-8-sig',newline='') as stream:
                first=next(csv.DictReader(stream))
                durations=json.loads(first['label'])['durations']
            # Legacy 60 s and extended background blocks cover the full short plan.
            duration_ok=(list(times)==durations or (role=='test_bg' and len(durations)==3
                         and durations[0]==2 and durations[1]>=20 and durations[2]==3))
            done=bool(m['complete'] and not m.get('error') and duration_ok
                      and q['status'] in ('PASS','REVIEW')
                      and not {'引导提前结束','未记录引导结束事件'}.intersection(q['issues'])
                      and Counter(m['planned_order'])==wanted and trials['counts']==dict(wanted)
                      and trials['completed']==sum(wanted.values())
                      and all((p/f).is_file() for f in ('imu.csv','emg.csv')))
            state={'PASS':'已录','REVIEW':'待复核'}.get(q['status']) if done else '未达标'
            result[role]=dict(done=done,state=state,folder=p.name,quality=q['status'],
                              issues=q['issues'],durations=durations)
        except (OSError,ValueError,KeyError,TypeError,StopIteration,AttributeError,IndexError):
            continue
    return result
