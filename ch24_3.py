import time
import numpy as np
import torch
from arm import Arm
from push import left, push
from think import choose

world, arm = torch.load("world.pt", weights_only=False), Arm()

def dream(arm):
    """시뮬레이터 대신 신경망에게 결과를 묻는다."""
    block = arm.block_pos()[:2]
    def cost(tries):
        asked = np.column_stack([np.tile(block, (len(tries), 1)), tries])
        with torch.no_grad():
            return np.linalg.norm(
                block + world(torch.tensor(np.float32(asked))).numpy() - arm.goal[:2], axis=1
            )
    return cost

gaps, spent = [], 0
for seed in range(50):
    arm.reset(seed)
    line = [left(arm)]
    for _ in range(5):
        if line[-1] > 0.03:                                      # 3cm 안에 들어오면 그만 민다
            start = time.time()
            how = choose(dream(arm), count=512)
            spent += time.time() - start
            push(arm, how)
        line.append(left(arm))
    gaps.append(line)
gaps = np.array(gaps)
np.save("data/dream.npy", gaps)
for turn in range(1, 6):
    print(
        f"{turn}번 안에: 남은 거리 {np.median(gaps[:, turn]) * 100:.1f}cm, "
        f"원 안 {np.mean(gaps[:, turn] < 0.045):.0%}"
    )
print(f"2,048번 상상하는 데 걸린 시간 {spent / 50 / 3 * 1000:.0f}ms 안팎")
# 1번 안에: 남은 거리 7.6cm, 원 안 20%
# 2번 안에: 남은 거리 3.6cm, 원 안 58%
# 3번 안에: 남은 거리 2.1cm, 원 안 74%
# 4번 안에: 남은 거리 2.0cm, 원 안 80%
# 5번 안에: 남은 거리 2.0cm, 원 안 80%
# 2,048번 상상하는 데 걸린 시간 7ms 안팎
