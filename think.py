"""후보를 뽑아 상상해 보고, 좋은 것들 근처에서 다시 뽑는다(CEM)."""
import mujoco
import numpy as np
from push import left, push

def choose(cost, size=3, count=48, turns=4, seed=0):
    """cost(후보들)가 가장 작은 후보를 찾는다."""
    rng, middle, wide, best = np.random.default_rng(seed), np.zeros(size), np.ones(size), (np.inf, None)
    for _ in range(turns):
        tries = np.clip(middle + wide * rng.normal(size=(count, size)), -2, 2)
        costs = cost(tries)
        top = np.argsort(costs)[:8]
        middle, wide = tries[top].mean(0), tries[top].std(0) + 0.02
        if costs[top[0]] < best[0]:
            best = costs[top[0]], tries[top[0]]
    return best[1]

def imagine(arm):
    """후보마다 지금 상태에서 해 보고 되돌린 뒤, 남은 거리를 돌려주는 함수를 만든다."""
    now = mujoco.MjData(arm.model)
    mujoco.mj_copyData(now, arm.model, arm.data)
    def cost(tries):
        result = []
        for how in tries:
            push(arm, how)
            result.append(left(arm))
            mujoco.mj_copyData(arm.data, arm.model, now)         # 없던 일로 하고 다음 상상으로
        return np.array(result)
    return cost
