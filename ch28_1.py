from bc import Policy
from catch import collect, moving, score, spot

for name, look in [("자리만", spot), ("자리와 빠르기", moving)]:
    policy = Policy(*collect(look), chunk=20)
    policy.fit(6000)
    for use in [5, 10, 20]:
        slow, fast = score(policy, look, use)
        print(f"{name}, {use:2d}개씩 실행: 느린 벨트 {slow:4.0%}, 빠른 벨트 {fast:4.0%}")
# 자리만,  5개씩 실행: 느린 벨트  84%, 빠른 벨트  73%
# 자리만, 10개씩 실행: 느린 벨트  45%, 빠른 벨트  76%
# 자리만, 20개씩 실행: 느린 벨트  29%, 빠른 벨트  55%
# 자리와 빠르기,  5개씩 실행: 느린 벨트  94%, 빠른 벨트  94%
# 자리와 빠르기, 10개씩 실행: 느린 벨트  98%, 빠른 벨트  98%
# 자리와 빠르기, 20개씩 실행: 느린 벨트  96%, 빠른 벨트  96%
