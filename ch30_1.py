import json
from itertools import combinations
import numpy as np
from expert import plan
from two import COLORS, TwoArm

arm, rows, colors = TwoArm(), [], []
pairs = [pair for pair in combinations(COLORS, 2) if set(pair) != {"초록", "노란"}]
for number in range(240):
    pair = pairs[number % len(pairs)]
    for target, other in (pair, pair[::-1]):                     # 같은 배치에서 말만 바꿔 두 번
        arm.reset(1000 + number, target, other)
        new = []
        for action in plan(arm):
            new.append((arm.things(), arm.state(), action, len(colors)))
            arm.step(action)
        if arm.success():
            rows += new
            colors.append(target)
things, obs, act, eps = map(np.array, zip(*rows))
np.savez("data/two.npz", things=things, obs=np.float32(obs), act=np.float32(act), eps=eps)
json.dump(colors, open("data/two_colors.json", "w"))
print("보여 준 색의 짝:", len(pairs), "가지, 에피소드", len(colors), "순간", len(rows))
# 보여 준 색의 짝: 5 가지, 에피소드 480 순간 47040
