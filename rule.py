"""카메라로 찾은 자리에 시범자를 보내는 규칙 로봇."""
import numpy as np
from expert import plan

def pick_at(arm, spot):
    """블록이 spot에 반듯하게 놓여 있다고 믿고 집어 옮긴다."""
    place = slice(arm.block, arm.block + 7)
    true = arm.data.qpos[place].copy()
    arm.data.qpos[place] = [*spot, 0.0125, 1, 0, 0, 0]          # 믿는 자리를 적어 넣고
    path = plan(arm)
    arm.data.qpos[place] = true                                 # 진짜 자리로 되돌린다
    for action in path:
        arm.step(action)
    return arm.success()
