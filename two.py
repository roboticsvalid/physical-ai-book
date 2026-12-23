"""색이 다른 블록 두 개가 놓인 책상. 색은 네 가지 가운데 둘이 뽑힌다."""
from pathlib import Path
import mujoco
import numpy as np
from arm import Arm

COLORS = {
    "빨간": (0.92, 0.16, 0.14), "초록": (0.10, 0.66, 0.30), "파란": (0.15, 0.35, 0.90),
    "노란": (0.98, 0.78, 0.10),
}

class TwoArm(Arm):
    def __init__(self, xml=None):
        super().__init__(xml=xml or Path(__file__).parent / "so101" / "two.xml")
        self.places = [self.block, self.model.joint("green").qposadr[0]]

    def reset(self, seed=None, target="빨간", other=None):
        """target 색과 other 색 블록을 6cm 넘게 떨어뜨려 놓는다. 집어야 할 것은 target이다."""
        other = other or ("빨간" if target == "초록" else "초록")
        super().reset(seed)
        rng, spots = np.random.default_rng(seed), []
        while len(spots) < 2:
            spot = rng.uniform([0.17, 0.02], [0.25, 0.13])
            if not spots or np.linalg.norm(spot - spots[0]) > 0.06:
                spots.append(spot)
        order = sorted([target, other])   # 색의 자리는 무엇을 시키는지와 상관없이 정해진다
        self.where = dict(zip(order, self.places if rng.random() < 0.5 else self.places[::-1]))
        for color, place in self.where.items():
            self.model.geom("block" if place == self.places[0] else "green").rgba[:3] = COLORS[color]
        for place, (x, y) in zip(self.places, spots):
            turn = rng.uniform(-0.4, 0.4)
            self.data.qpos[place:place + 7] = [x, y, 0.0125, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
        mujoco.mj_step(self.model, self.data, 20)
        self.block = self.where[target]                          # 시범자와 채점이 이 블록을 쓴다

    def things(self):
        """책상 위의 물건 목록: 블록마다 (x, y, z, 빨강, 초록, 파랑)."""
        color = [self.model.geom(name).rgba[:3] for name in ("block", "green")]
        return np.array(
            [[*self.data.qpos[p : p + 3], *c] for p, c in zip(self.places, color)], np.float32
        )
