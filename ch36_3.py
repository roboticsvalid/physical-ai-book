import numpy as np
from arm import HOME, Arm
from demos import observe
from expert import plan
from fix import pack, train
from rollout import run
from twin import Twin

power, drag, stick, late = np.load("data/twin.npy")
real = Twin(power=0.45, drag=2.2, stick=3.0, late=2)

def learn(arm):
    rows, count, tried = [], 0, 0
    while count < 50:
        arm.reset(1000 + tried)
        tried, new = tried + 1, []
        for action in [*plan(arm), *[HOME] * 6]:                 # 늦는 만큼 끝을 조금 늘린다
            new.append((observe(arm), action, count))
            arm.step(action)
        if arm.success():
            rows, count = rows + new, count + 1
    return train(pack(rows))

for name, arm in [("원래 모형", Arm()), ("맞춘 모형", Twin(power, drag, stick, int(late)))]:
    policy = learn(arm)
    line = [
        sum(run(policy, seed, use, ticks=160, arm=real) for seed in range(100)) for use in (5, 10, 20)
    ]
    print(
        f"{name}에서 배움 → 실물 역할에서: 5개씩 실행 {line[0]}%, 10개씩 {line[1]}%, 20개씩 {line[2]}%"
    )
# 원래 모형에서 배움 → 실물 역할에서: 5개씩 실행 32%, 10개씩 98%, 20개씩 100%
# 맞춘 모형에서 배움 → 실물 역할에서: 5개씩 실행 96%, 10개씩 100%, 20개씩 100%
