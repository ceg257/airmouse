"""Stable event codes and Chinese instructions for the supplemental recording.

2026-12-06 修订（简化版）：
  * 只保留三种录制：目标手势 / 静息 / 干扰；
  * 删除 background（连续使用背景）与 hard_negative（近失动作）；
  * distractor 语义扩充为 8 种明确非目标活动（进 other 监督），每类默认 3 次。
"""

TARGETS = {
    'index_click': '食指快速点击一次：按下后立即回位，没有保持段',
    'index_double_click': '食指自然快速连点两次，然后回位',
    'middle_click': '拇指与中指短捏一次，立即松开回位',
    'pinch': '拇指与食指短捏一次，立即松开回位',
    'clutch_thumb_ring': '拇指与无名指快速点击一次：按下后立即回位，没有保持段',
}

# 明确不是目标动作的活动 → 进 other 监督
DISTRACTORS = {
    'other_arm_lift': '前臂抬起：肘部弯曲把前臂抬离桌面再放回，手指保持自然',
    'other_arm_move': '前臂平移：保持前臂离桌面，像移动空鼠一样左右平移，手指不点击',
    'other_arm_side': '前臂侧移：前臂向身体内侧/外侧平移再回位，手腕不转、手指不点',
    'other_forearm_rotate': '前臂旋前/旋后：手掌从朝上翻到朝下再翻回，手指自然',
    'other_wrist_turn': '手腕左右转：手腕向尺侧/桡侧偏转再回正，前臂不动',
    'other_wrist_flex': '手腕屈伸：手腕上翘/下压再回正，手指不点击',
    'other_grip_adjust': '握姿调整：手指整体松开再轻握（不形成 pinch、不点击），像调整握持',
    'other_hand_relax': '甩手放松：手腕放松甩动/抖手 2–3 次',
}

REST = {
    'rest_supported': '前臂放在桌上，放松并保持静止',
    'rest_aiming': '保持空鼠使用姿势，手指不动',
}

PRESETS = {
    'target': (TARGETS, 5, (2, 2, 3)),
    'distractor': (DISTRACTORS, 3, (2, 3, 2)),
    'rest': (REST, 1, (2, 25, 2)),
}
MANUAL_LABELS = list(REST) + list(DISTRACTORS) + ['review_needed']


def describe(code):
    for codes in (TARGETS, DISTRACTORS, REST):
        if code in codes:
            return codes[code]
    return code
