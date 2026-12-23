from demos import collect
from fix import train
from trouble import snatch, test

for episodes in [50, 100]:
    policy = train(collect(episodes), steps=6000)
    print(f"시범 {episodes}번: 평소 {test(policy):.0%}, 블록을 치우면 {test(policy, snatch):.0%}")
# 시범 50번: 평소 100%, 블록을 치우면 0%
# 시범 100번: 평소 100%, 블록을 치우면 0%
