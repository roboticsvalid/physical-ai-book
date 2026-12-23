"""정책의 명령을 로봇에 보내기 전에 거른다."""
import numpy as np

class Guard:
    def __init__(self, arm, jump=0.25):
        self.low, self.high = arm.model.actuator_ctrlrange.T
        self.jump, self.count = jump, 0   # 한 번에 움직일 수 있는 최대 각도(라디안)

    def check(self, arm, action):
        """막을 것을 막은 명령을 돌려준다. 고친 횟수를 센다."""
        if not np.all(np.isfinite(action)):                      # 숫자가 깨졌으면 제자리에서 버틴다
            self.count += 1
            return arm.data.ctrl.copy()
        now = arm.data.ctrl
        safe = now + np.clip(action - now, -self.jump, self.jump)
        safe[5] = action[5]                                      # 집게는 빨리 닫혀야 하므로 막지 않는다
        safe = np.clip(safe, self.low, self.high)
        self.count += bool(np.abs(safe - action).max() > 1e-6)
        return safe
