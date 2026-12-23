"""키보드로 시범 보이기. python teleop.py  (맥은 mjpython teleop.py)"""
import time
from pathlib import Path
import mujoco.viewer
import numpy as np
from arm import FPS, Arm
from expert import CLOSE, OPEN
from ik import solve

UP, DOWN, LEFT, RIGHT, PGUP, PGDN, ENTER, END = 265, 264, 263, 262, 266, 267, 257, 269
MOVE = {
    UP: (1, 0, 0), DOWN: (-1, 0, 0), LEFT: (0, 1, 0), RIGHT: (0, -1, 0), PGUP: (0, 0, 1),
    PGDN: (0, 0, -1),
}

class Teleop:
    """키를 누를 때마다 목표를 1cm 옮기고, 손끝은 목표를 천천히 따라간다."""
    def __init__(self, arm):
        self.want = self.now = arm.tip()
        self.grip, self.done = OPEN, False

    def press(self, key):
        if key in MOVE:
            self.want = np.clip(
                self.want + 0.01 * np.array(MOVE[key]), [0.12, -0.20, 0.012], [0.30, 0.20, 0.12]
            )
        if key == ENTER:
            self.grip = CLOSE if self.grip == OPEN else OPEN
        self.done = self.done or key == END

    def action(self, arm):
        gap = self.want - self.now
        self.now = self.now + gap * min(1, 0.008 / (np.linalg.norm(gap) + 1e-9))     # 한 번에 8mm까지만
        return np.append(solve(arm, self.now, steps=40)[0], self.grip)

if __name__ == "__main__":
    arm, seed, done = Arm(), int(time.time()), []
    arm.reset(seed)
    hand = Teleop(arm)
    with mujoco.viewer.launch_passive(arm.model, arm.data, key_callback=hand.press) as view:
        while view.is_running() and not hand.done:
            start = time.time()
            done.append(hand.action(arm))
            arm.step(done[-1])
            view.sync()   # 창에 새 모습을 그린다
            time.sleep(max(0, 1 / FPS - (time.time() - start)))
    print("성공" if arm.success() else "실패", len(done) / FPS, "초")
    Path("data").mkdir(exist_ok=True)
    np.savez(f"data/hand_{seed}.npz", seed=seed, actions=done)
