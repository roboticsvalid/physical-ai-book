"""실패를 고치는 시범을 모으는 도구."""
import numpy as np
from bc import Policy
from demos import observe
from expert import plan

def train(data, steps=4000, seed=0):
    policy = Policy(*data, chunk=20, seed=seed)
    policy.fit(steps)
    return policy

def pack(rows):
    obs, act, eps = zip(*rows)
    return np.array(obs), np.array(act, np.float32), np.array(eps)

def join(a, b):
    """데이터 두 묶음을 잇는다. 에피소드 번호가 겹치지 않게 뒤로 민다."""
    return tuple(np.concatenate([x, y]) for x, y in zip(a, (b[0], b[1], b[2] + a[2].max() + 1)))

def show(arm, rows, number, start=None):
    """지금 자세에서 시범을 보이고, 성공했을 때만 rows에 더한다."""
    new = []
    for action in plan(arm, start=arm.data.ctrl.copy() if start is None else start):
        new.append((observe(arm), action, number))
        arm.step(action)
    if arm.success():
        rows += new
