"""시범을 돌리며 화면, 관절 각도, 명령, 에피소드 번호를 메모리에 모은다."""
import numpy as np
from expert import plan

def film(arm, seeds, before_shot=lambda: None, start=lambda arm, seed: arm.reset(seed)):
    rows = []
    for number, seed in enumerate(seeds):
        start(arm, seed)
        for action in plan(arm):
            before_shot()                                        # 찍기 직전에 모습을 바꾼다
            both = np.stack([arm.image("front"), arm.image("wrist_cam")]).transpose(0, 3, 1, 2)
            rows.append((both, arm.state(), action, number))
            arm.step(action)
    images, state, act, eps = map(np.array, zip(*rows))
    return images, state.astype(np.float32), act.astype(np.float32), eps
