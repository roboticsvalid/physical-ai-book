"""갈림길 문제: 기둥(가운데, 반지름 0.35)을 왼쪽이나 오른쪽으로 돌아가는 길 400개."""
import numpy as np
import torch

def demos(count=400, points=16, seed=0):
    rng, t = np.random.default_rng(seed), np.linspace(0, 1, points)
    side = rng.choice([-1, 1], count) * rng.normal(0.65, 0.05, count)        # 왼쪽(-) 아니면 오른쪽(+)
    x, y = side[:, None] * np.sin(np.pi * t), np.tile(2 * t - 1, (count, 1))
    return torch.tensor(np.stack([x, y], -1), dtype=torch.float32)

def crash(paths):
    """길마다 기둥에 부딪히는지 알려 준다."""
    return paths.norm(dim=-1).min(dim=-1).values < 0.35
