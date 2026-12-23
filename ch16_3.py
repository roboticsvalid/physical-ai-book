import torch
from arm import Arm
from demos import collect, observe
from fix import join, pack, show, train
from trouble import snatch, test

base, arm, rows = collect(50), Arm(), []
policy = train(base, steps=6000)
for number in range(20):
    arm.reset(2000 + number)
    t, takeover = 0, (30, 40, 50)[number % 3]
    while t < takeover:                                          # 여기까지는 정책이 운전한다
        for action in policy.act(observe(arm))[:10]:
            arm.step(action)
            t += 1
            snatch(arm, t)
    show(arm, rows, number)                                      # 넘겨받아 다시 집는다
better = train(join(base, pack(rows)), steps=6000)
torch.save((policy, better), "fixed.pt")
print(f"고치기 전: 평소 {test(policy):.0%}, 블록을 치우면 {test(policy, snatch):.0%}")
print(f"고친 뒤  : 평소 {test(better):.0%}, 블록을 치우면 {test(better, snatch):.0%}")
# 고치기 전: 평소 100%, 블록을 치우면 0%
# 고친 뒤  : 평소 100%, 블록을 치우면 97%
