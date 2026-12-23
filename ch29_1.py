import numpy as np
from demos import observe
from duo import Duo, plan

arm, rows, wins, tried = Duo(), [], 0, 0
while wins < 200:
    arm.reset(1000 + tried)
    tried, new = tried + 1, []
    for action in plan(arm):
        new.append((observe(arm), action, wins))
        arm.step(action)
    if arm.success():
        rows, wins = rows + new, wins + 1
obs, act, eps = zip(*rows)
np.savez("data/duo.npz", obs=np.array(obs), act=np.array(act, np.float32), eps=np.array(eps))
print(f"{tried}번 해서 200번 성공, 한 번에 {len(new) / 20:.1f}초, 명령 {act[0].shape[0]}개씩")
# 224번 해서 200번 성공, 한 번에 8.6초, 명령 12개씩
