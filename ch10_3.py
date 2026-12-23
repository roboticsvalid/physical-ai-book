import numpy as np
import torch
from arm import Arm
from demos import observe

def ensemble(policy, arm, ticks=140, fade=0.01):
    """매번 예측하고, 지금 순간에 대한 예측을 모두 모아 평균 낸다."""
    made, done = [], []
    for t in range(ticks):
        made.append((t, policy.act(observe(arm))))
        made = [(t0, c) for t0, c in made if t - t0 < len(c)]   # 지금 순간이 들어 있는 묶음만 남긴다
        votes = np.array([c[t - t0] for t0, c in made])
        weight = np.exp(-fade * np.arange(len(votes)))   # 먼저 한 예측에 조금 더 무게를 준다
        done.append(np.average(votes, axis=0, weights=weight))
        arm.step(done[-1])
    return done

def chunks(policy, arm, use):
    done = []
    while len(done) < 140:
        for action in policy.act(observe(arm))[:use]:
            arm.step(action)
            done.append(action)
    return done

policy, arm = torch.load("bc_20.pt", weights_only=False), Arm()
for name, drive in [
    ("5개씩 실행", lambda: chunks(policy, arm, 5)),
    ("겹쳐서 평균", lambda: ensemble(policy, arm)),
]:
    wins, jerk = 0, []
    for seed in range(50):
        arm.reset(seed)
        done = np.array(drive())
        wins += arm.success()
        jerk.append(np.abs(np.diff(done, n=2, axis=0)).mean() * 1000)
    print(f"{name}: 성공률 {wins / 50:.0%}, 덜컥거림 {np.mean(jerk):.2f}")
# 5개씩 실행: 성공률 98%, 덜컥거림 12.17
# 겹쳐서 평균: 성공률 100%, 덜컥거림 3.60
