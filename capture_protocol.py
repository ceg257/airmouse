"""Stable event codes and Chinese instructions for the supplemental recording."""

TARGETS = {
    'index_click': '食指快速点击一次：按下后立即回位，没有保持段',
    'middle_click': '中指快速点击一次：按下后立即回位，没有保持段',
    'pinch': '拇指与食指捏合，保持一段时间（自然即可、可长可短），然后松开回位；回位是动作的一部分',
    'clutch_thumb_ring': '拇指与无名指快速点击一次：按下后立即回位，没有保持段',
}
DISTRACTORS = {
    'other_arm_lift': '抬起前臂再放回，手指保持自然',
    'other_arm_move': '像移动空鼠一样左右移动前臂',
    'other_wrist_turn': '自然转腕再回正',
    'other_grip_adjust': '调整握姿，避免做出目标手势',
    'other_finger_adjust': '轻微调整单指姿势，不完成点击或捏合',
}
REST = {
    'rest_supported': '前臂放在桌上，放松并保持静止',
    'rest_aiming': '保持空鼠使用姿势，手指不动',
}
BACKGROUND = {'background_use': '自然移动、转腕、暂停和换姿势，全程不做四个目标手势'}
PRESETS = {
    'target': (TARGETS, 5, (2, 2, 3)),
    'distractor': (DISTRACTORS, 5, (2, 3, 2)),
    'rest': (REST, 1, (2, 25, 2)),
    'background': (BACKGROUND, 1, (2, 120, 3)),
}
MANUAL_LABELS = list(REST) + list(DISTRACTORS) + list(BACKGROUND) + ['review_needed']


def describe(code):
    for codes in (TARGETS, DISTRACTORS, REST, BACKGROUND):
        if code in codes:
            return codes[code]
    return code
