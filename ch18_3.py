import numpy as np
import torch
from arm import Arm
from demos import collect, observe
from fix import join, pack, show
from team import Team

team, arm, line = torch.load("team.pt", weights_only=False), Arm(), 0.018

def work(team, seed, ticks=140):
    """자신 있는 동안만 움직인다. '성공', '실패', '도움' 가운데 하나를 돌려준다."""
    arm.reset(seed)
    for t in range(0, ticks, 10):
        chunk = team.act(observe(arm))[:10]
        if t < 20 and team.doubt > line:                         # 블록에 닿기 전에만 멈출 수 있다
            return "도움"
        for action in chunk:
            arm.step(action)
    return "성공" if arm.success() else "실패"

def report(name, team):
    done = [work(team, seed) for seed in range(100)]
    print(name, {word: done.count(word) for word in ("성공", "실패", "도움")})

report("처음    ", team)
rows, number = [], 0
for seed in range(2000, 2100):   # 도움을 청한 자리에서만 사람이 시범을 보인다
    if number < 8 and work(team, seed) == "도움":
        arm.reset(seed)
        show(arm, rows, number)
        number += 1
report("배운 뒤 ", Team(join(collect(10), pack(rows))))
# 처음     {'성공': 63, '실패': 2, '도움': 35}
# 배운 뒤  {'성공': 98, '실패': 2, '도움': 0}
