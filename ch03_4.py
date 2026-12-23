import numpy as np
from arm import Arm
from ik import solve

arm = Arm()
arm.reset(seed=0)
corners = np.array([[0.18, 0], [0.24, 0], [0.24, 0.06], [0.18, 0.06], [0.18, 0]])
far = []
for a, b in zip(corners[:-1], corners[1:]):
    for s in np.linspace(0, 1, 30):                          # 한 변을 1.5초에 걸쳐 간다
        target = np.append(a + (b - a) * s, 0.03)
        joints, _ = solve(arm, target, steps=30)
        arm.step(np.append(joints, 0.3))
        far.append(np.linalg.norm(arm.tip() - target) * 1000)
print(f"길에서 벗어난 거리: 평균 {np.mean(far[10:]):.1f}mm, 최대 {np.max(far[10:]):.1f}mm")
# 길에서 벗어난 거리: 평균 0.7mm, 최대 2.4mm
