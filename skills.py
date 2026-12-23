"""서랍 일을 세 기술로 나눈다: 열기, 넣기, 닫기. 기술마다 시범을 모아 정책을 하나씩 만든다."""
import mujoco
import numpy as np
from bc import Policy
from drawer import see
from expert import CLOSE, OPEN, smooth
from ik import solve
from stack import angle

KNOB, IN = 0.265, 0.24                                           # 닫힌 손잡이의 x, 서랍 안쪽의 x

def script(arm, skill):
    """지금 장면에서 그 기술을 해내는 대본."""
    (x, y), turn, (side, opened) = arm.block_pos()[:2], angle(arm, arm.block), arm.where()
    knob = KNOB - opened
    return {
        "열기": [
            ((knob, side, 0.07), 0, OPEN, 16),
            ((knob, side, 0.025), 0, OPEN, 12),
            ((knob, side, 0.025), 0, CLOSE, 8),
            ((KNOB - 0.075, side, 0.025), 0, CLOSE, 20),
            ((KNOB - 0.075, side, 0.025), 0, OPEN, 6),
            ((KNOB - 0.075, side, 0.08), 0, OPEN, 10),
        ],
        "넣기": [
            ((x, y, 0.07), turn, OPEN, 16),
            ((x, y, 0.012), turn, OPEN, 12),
            ((x, y, 0.012), turn, CLOSE, 8),
            ((x, y, 0.08), turn, CLOSE, 12),
            ((IN, side, 0.08), 0, CLOSE, 18),
            ((IN, side, 0.04), 0, CLOSE, 8),
            ((IN, side, 0.04), 0, OPEN, 6),
            ((IN, side, 0.08), 0, OPEN, 8),
        ],
        "닫기": [
            ((0.155, side, 0.08), 0, CLOSE, 14),
            ((0.155, side, 0.03), 0, CLOSE, 10),
            ((KNOB - 0.003, side, 0.03), 0, CLOSE, 20),
            ((0.23, side, 0.08), 0, CLOSE, 10),
        ],
    }[skill]

def inside(arm):
    """블록이 서랍 안에 있으면 True."""
    (x, y, z), (side, opened) = arm.block_pos(), arm.where()
    return bool(0.275 - opened < x < 0.36 - opened and abs(y - side) < 0.05 and z < 0.05)

def ended(arm, skill):
    """그 기술이 끝났는지 장면을 보고 판단한다."""
    return {"열기": arm.where()[1] > 0.06, "넣기": inside(arm), "닫기": arm.where()[1] < 0.015}[skill]

def begin(arm, skill, rng):
    """기술을 시작할 만한 장면을 무작위로 만든다. 팔은 책상 위 아무 데나 떠 있다."""
    arm.reset(int(rng.integers(1 << 30)))
    side = arm.where()[0]
    arm.data.qpos[arm.slide] = {
        "열기": rng.uniform(0, 0.04),
        "넣기": rng.uniform(0.062, 0.08),
        "닫기": rng.uniform(0.03, 0.08),
    }[skill]
    if skill == "닫기":
        arm.data.qpos[arm.block : arm.block + 3] = [
            0.317 - arm.data.qpos[arm.slide] + rng.uniform(-0.015, 0.015),
            side + rng.uniform(-0.02, 0.02),
            0.02,
        ]
    pose = solve(
        arm, np.array([rng.uniform(0.17, 0.24), rng.uniform(-0.13, 0.06), rng.uniform(0.07, 0.1)])
    )[0]
    arm.data.qpos[:6] = arm.data.ctrl[:6] = np.append(pose, rng.choice([OPEN, CLOSE]))
    mujoco.mj_step(arm.model, arm.data, 40)

def learn(arm, skill, demos=100, seed=0):
    rng, rows, count = np.random.default_rng(seed), [], 0
    while count < demos:
        begin(arm, skill, rng)
        now, new = arm.data.ctrl.copy(), []
        for spot, turn, grip, n in script(arm, skill):
            to = np.append(solve(arm, np.array(spot), turn)[0], grip)
            for action in smooth(now, to, n):
                new.append((see(arm), action, count))
                arm.step(action)
            now = to
        if ended(arm, skill):
            rows, count = rows + new, count + 1
    obs, act, eps = zip(*rows)
    policy = Policy(np.array(obs), np.array(act, np.float32), np.array(eps), chunk=20)
    policy.fit(6000)
    return policy
