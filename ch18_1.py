import numpy as np
import torch
from arm import Arm
from demos import collect, observe
from rollout import run
from team import Team

arm, team = Arm(), Team(collect(10))
torch.save(team, "team.pt")
alone = np.mean([run(team.members[0], seed, 10, arm=arm) for seed in range(100)])
wins, doubts = [], []
for seed in range(100):
    arm.reset(seed)
    team.act(observe(arm))
    doubts.append(team.doubt)                                    # 움직이기 전에 잰 의심
    wins.append(run(team, seed, 10, arm=arm))
wins, doubts = np.array(wins), np.array(doubts)
np.savez("data/doubt.npz", wins=wins, doubts=doubts)
print(f"혼자 {alone:.0%}, 다섯이 함께 {wins.mean():.0%}")
print(
    f"성공한 일의 의심 {np.median(doubts[wins]):.4f}, 실패한 일의 의심 {np.median(doubts[~wins]):.4f}"
)
# 혼자 48%, 다섯이 함께 74%
# 성공한 일의 의심 0.0075, 실패한 일의 의심 0.0329
