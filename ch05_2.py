from arm import Arm
from rule import pick_at
from spot import find

arm, wins = Arm(), 0
for seed in range(100):
    arm.reset(seed)
    wins += pick_at(arm, find(arm))
print(f"규칙 로봇 {wins}/100 성공")
# 규칙 로봇 100/100 성공
