import numpy as np
from arm import Arm
from autokey import drive
from demos import observe
from fix import pack
from grow import move, tips

arm, first, rows, wins = Arm(), [], [], 0

def play(path, number):
    """길을 돌려 보며 관측과 명령을 적고, 성공했을 때만 더한다."""
    new = []
    for action in path:
        new.append((observe(arm), action, number))
        arm.step(action)
    if arm.success():
        rows.extend(new)
    return arm.success()

for seed in [1000, 1001, 1002]:                                   # 사람이 보인 시범
    arm.reset(seed)
    old, path = arm.block_pos(), np.array(drive(arm))
    first.append((path, tips(arm, path), path[:, 5], old))
for number, (path, *_) in enumerate(first):
    arm.reset(1000 + number)
    play(path, number)
np.savez("data/three.npz", *pack(rows))

rows.clear()
for number in range(100):
    arm.reset(5000 + number)                                      # 새 자리에 놓인 블록
    wins += play(move(arm, *first[number % 3][1:]), number)
np.savez("data/grown.npz", *pack(rows))
print(f"사람의 시범 3번 → 새 시범 100번 가운데 {wins}번 성공, 순간 {len(rows)}개")
# 사람의 시범 3번 → 새 시범 100번 가운데 100번 성공, 순간 20520개
