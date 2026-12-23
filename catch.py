"""컨베이어 시범을 모으고, 관측을 바꿔 가며 정책을 시험한다."""
import numpy as np
from belt import Belt, plan

def spot(arm):
    """관절 각도와 블록의 자리."""
    return np.concatenate([arm.state(), arm.block_pos()]).astype(np.float32)

def moving(arm):
    """여기에 블록의 빠르기까지. 한 순간 전의 자리와 비교해 구한다."""
    return np.append(spot(arm), (arm.block_pos() - arm.before) * 20).astype(np.float32)

def collect(look, episodes=150):
    arm, rows, count, tried = Belt(), [], 0, 0
    while count < episodes:
        arm.reset(1000 + tried)
        tried, new = tried + 1, []
        for action in plan(arm):
            new.append((look(arm), action, count))
            arm.step(action)
        if arm.success():
            rows, count = rows + new, count + 1
    obs, act, eps = zip(*rows)
    return np.array(obs), np.array(act, np.float32), np.array(eps)

def score(policy, look, use=10, episodes=100):
    """느린 벨트(초속 2.5cm 아래)와 빠른 벨트로 나눠 성공률을 돌려준다."""
    arm, fast, wins = Belt(), [], []
    for seed in range(episodes):
        arm.reset(seed)
        fast.append(arm.speed > 0.025)
        for _ in range(0, 140, use):
            for action in policy.act(look(arm))[:use]:
                arm.step(action)
        wins.append(arm.success())
    fast, wins = np.array(fast), np.array(wins)
    return wins[~fast].mean(), wins[fast].mean()
