import numpy as np
import torch
from arm import Arm
from expert import plan

def watched(policy, seen, size=16):
    """화면을 size칸씩 가려 보고 명령이 얼마나 달라지는지 (카메라, 세로, 가로) 표로 돌려준다."""
    images, state = seen
    base = policy.act(seen)
    table = np.zeros((2, 96 // size, 128 // size))
    for cam, row, col in np.ndindex(table.shape):
        covered = images.clone()
        covered[cam, :, row * size:(row + 1) * size, col * size:(col + 1) * size] = 128
        table[cam, row, col] = np.abs(policy.act((covered, state)) - base).mean()
    return table

policy, arm = torch.load("eye.pt", weights_only=False).eval(), Arm()
arm.reset(3)
for action in plan(arm)[:20]:                                    # 블록 위까지 데려다 놓는다
    arm.step(action)
table = watched(policy, policy.see(arm))
for cam, name in enumerate(["앞", "손목"]):
    row, col = np.unravel_index(table[cam].argmax(), table[cam].shape)
    print(f"{name} 카메라: 가장 중요한 칸은 위에서 {row + 1}번째, 왼쪽에서 {col + 1}번째")
print("앞 카메라와 손목 카메라의 비중:", (table.sum(axis=(1, 2)) / table.sum()).round(2))
# 앞 카메라: 가장 중요한 칸은 위에서 3번째, 왼쪽에서 5번째
# 손목 카메라: 가장 중요한 칸은 위에서 4번째, 왼쪽에서 5번째
# 앞 카메라와 손목 카메라의 비중: [0.06 0.94]
