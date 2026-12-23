import numpy as np
from arm import Arm
from bc import Policy
from demos import observe
from expert import plan
from rollout import score

def collect(flaw, episodes=50):
    arm, rng, rows = Arm(), np.random.default_rng(0), []
    for ep in range(episodes):
        arm.reset(1000 + ep)
        spot = arm.data.qpos[arm.block:arm.block + 2]
        true, bad = spot.copy(), rng.random() < 0.5
        if bad and flaw == "빗나감":
            spot += rng.uniform(-0.03, 0.03, 2)                   # 블록이 3cm쯤 옆에 있다고 착각한다
        path = plan(arm)
        spot[:] = true
        if bad and flaw == "멈춤":
            stop = rng.choice([14, 16, 18, 28])                   # 블록 근처에서 1.5초 망설인다
            path = np.insert(path, stop, np.repeat(path[stop - 1:stop], 30, axis=0), axis=0)
        for action in path:
            rows.append((observe(arm), action, ep))
            arm.step(action)
    obs, act, eps = zip(*rows)
    return np.array(obs), np.array(act, np.float32), np.array(eps)

def trim(obs, act, eps):
    """명령이 바뀌지 않은 순간을 지운다. 에피소드의 첫 순간은 남긴다."""
    moved = np.abs(np.diff(act, axis=0)).max(axis=1) > 1e-3
    keep = np.append(True, moved | (np.diff(eps) > 0))
    return obs[keep], act[keep], eps[keep]

def test(data):
    rates = []
    for seed in range(3):
        policy = Policy(*data, chunk=20, seed=seed)
        policy.fit()
        rates.append(score(policy, use=10))
    return np.mean(rates)

slow = collect("멈춤")
for name, data in [
    ("깨끗한 시범", collect("")),
    ("망설임이 섞임", slow),
    ("망설임을 지움", trim(*slow)),
    ("빗나감이 섞임", collect("빗나감")),
]:
    print(f"{name}: 순간 {len(data[0])}개, 성공률 {test(data):.0%}")
# 깨끗한 시범: 순간 4900개, 성공률 100%
# 망설임이 섞임: 순간 5710개, 성공률 95%
# 망설임을 지움: 순간 4900개, 성공률 100%
# 빗나감이 섞임: 순간 4900개, 성공률 89%
