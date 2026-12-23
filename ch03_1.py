import mujoco
import numpy as np
from arm import HOME, Arm

arm = Arm()
poses = {
    "시작 자세": HOME,
    "팔 뻗기": [0, 0.6, -0.5, 1.4, 0, 0.3],
    "왼쪽으로": [-0.8, -0.4, 0.6, 1.3, 0, 0.3],
}
for name, q in poses.items():
    arm.data.qpos[:6] = q
    mujoco.mj_forward(arm.model, arm.data)                   # 시간은 흐르지 않고 위치만 다시 계산한다
    x, y, z = arm.tip() * 100
    print(f"{name:6s} 앞 {x:5.1f}cm, 옆 {y:+6.1f}cm, 높이 {z:4.1f}cm")
# 시작 자세  앞  20.5cm, 옆   -0.1cm, 높이  6.1cm
# 팔 뻗기   앞  31.4cm, 옆   -0.1cm, 높이  2.7cm
# 왼쪽으로   앞  15.7cm, 옆  +12.0cm, 높이  5.2cm
