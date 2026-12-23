"""시범 하나를 새 블록 자리로 옮겨 새 시범을 만든다."""
import mujoco
import numpy as np
from ik import solve

def tips(arm, path):
    """명령마다 손끝이 어디로 가라는 뜻인지 (x, y, z)로 바꾼다."""
    data, out = mujoco.MjData(arm.model), []
    for action in path:
        data.qpos[:6] = action
        mujoco.mj_forward(arm.model, data)
        out.append(data.site_xpos[arm.site].copy())
    return np.array(out)

def move(arm, tip, grip, old):
    """old 자리의 블록을 옮긴 시범(손끝 길, 집게)을 지금 블록 자리에 맞춘다."""
    shift = (arm.block_pos() - old) * [1, 1, 0]
    close = np.argmax(np.diff(grip) < -0.1)                       # 집게를 닫는 순간
    lift = close + np.argmax(tip[close:, 2] > 0.05)               # 다 들어 올린 순간
    drop = np.argmax(np.diff(grip) > 0.1)                         # 집게를 여는 순간
    much = np.interp(np.arange(len(tip)), [lift, (lift + drop) / 2], [1, 0])    # 옮긴 양: 1에서 0으로
    where = tip + much[:, None] * shift
    return np.array([np.append(solve(arm, w, steps=30)[0], g) for w, g in zip(where, grip)])
