import mujoco
import numpy as np
import torch
from drawer import Drawer
from helper import Helper
from judge import interval

arm, skills = Drawer(), torch.load("skills.pt", weights_only=False)

def day(seed, trouble):
    """치우라고 시키고, 도중에 무작위로 사고를 낸다. (성공, 도움 요청)을 돌려준다."""
    rng = np.random.default_rng(seed)
    arm.reset(seed)
    log = []
    robot = Helper(arm, skills, talk=log.append)
    robot.hear("책상 좀 치워 줘")
    when = rng.integers(4, 24) * 10 if trouble else -1
    while robot.t < 800 and robot.goal:
        if robot.t == when and arm.block_pos()[2] < 0.05:
            if rng.random() < 0.5:
                arm.data.qpos[arm.slide] = 0                     # 서랍을 닫아 버리거나
            else:                                                # 블록을 다른 데로 옮긴다
                arm.data.qpos[arm.block : arm.block + 3] = [
                    rng.uniform(0.17, 0.24),
                    rng.uniform(-0.14, -0.07),
                    0.0125,
                ]
            mujoco.mj_forward(arm.model, arm.data)
        robot.tick()
    return arm.done(), any("도움" in line for line in log)

for name, trouble in [("아무 일 없을 때", False), ("무작위 사고", True)]:
    result = np.array([day(seed, trouble) for seed in range(100)])
    wins, calls = result.sum(axis=0)
    low, high = interval(wins, 100)
    print(
        f"{name}: 성공 {wins}% ({low:.0%}~{high:.0%}), 도움 요청 {calls}번, "
        f"말없이 실패 {np.sum(~result[:, 0] & ~result[:, 1])}번"
    )
# 아무 일 없을 때: 성공 100% (96%~100%), 도움 요청 0번, 말없이 실패 0번
# 무작위 사고: 성공 86% (78%~91%), 도움 요청 14번, 말없이 실패 0번
