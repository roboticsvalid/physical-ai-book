import numpy as np
from drawer import Drawer, plan, see

arm, rows, wins = Drawer(), [], 0
for number in range(140):
    arm.reset(1000 + number)
    new = []
    for action in plan(arm):
        new.append((see(arm), action, wins))
        arm.step(action)
    if arm.done():
        rows, wins = rows + new, wins + 1
obs, act, eps = zip(*rows)
np.savez("data/drawer.npz", obs=np.array(obs), act=np.array(act, np.float32), eps=np.array(eps))
print(f"140번 가운데 {wins}번 성공, 한 번에 명령 {len(rows) // wins}개({len(rows) / wins / 20:.1f}초)")
# 140번 가운데 140번 성공, 한 번에 명령 214개(10.7초)
