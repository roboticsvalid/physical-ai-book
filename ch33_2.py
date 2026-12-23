import torch
from boss import slam, steal, work
from drawer import Drawer

arm, skills = Drawer(), torch.load("skills.pt", weights_only=False)
for handoff in [False, True]:
    wins = sum(work(arm, skills, seed, handoff=handoff)[0] for seed in range(50))
    print("넘기기 전에 " + ("기다린다" if handoff else "안 기다린다") + f": {wins / 50:.0%}")
print("평소:", work(arm, skills, 0)[1])
print("서랍을 닫아 버리면:", work(arm, skills, 0, slam)[1])
print("블록을 꺼내 놓으면:", work(arm, skills, 0, steal)[1])
# 넘기기 전에 안 기다린다: 54%
# 넘기기 전에 기다린다: 100%
# 평소: ['열기', '넣기', '닫기']
# 서랍을 닫아 버리면: ['열기', '넣기', '열기', '넣기', '닫기']
# 블록을 꺼내 놓으면: ['열기', '넣기', '닫기', '넣기', '닫기']
