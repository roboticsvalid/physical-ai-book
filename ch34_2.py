import numpy as np
import torch
from gate import understand
from two import TwoArm

policy, arm = torch.load("ear.pt", weights_only=False), TwoArm()

def work(heard, seconds=7):
    """heard는 {몇 번째 명령에서: 들은 말}. 실제로는 마이크를 듣는 쪽이 채워 준다."""
    doing, t = None, 0
    while t < seconds * 20:
        for when in [w for w in heard if t <= w < t + 10]:
            what, detail = understand(heard[when])
            print(f"  {when / 20:.1f}초 '{heard[when]}' → {what} {detail or ''}")
            doing = detail if what == "집기" else None if what == "멈춤" else doing
        if doing:
            policy.sentence = f"{doing} 블록을 원에 놓아"
        # 할 일이 없으면 그 자세로 버틴다
        chunk = policy.act(policy.see(arm))[:10] if doing else [arm.data.ctrl.copy()] * 10
        for action in chunk:
            arm.step(action)
            t += 1

def result():
    spots = {c: arm.data.qpos[p:p + 2] for c, p in arm.where.items()}
    return [c for c, spot in spots.items() if np.linalg.norm(spot - arm.goal[:2]) < 0.045] or "없음"

for heard in [
    {0: "초록 블록 옮겨 줘"},
    {0: "그거 옮겨", 20: "아 빨간 거"},
    {0: "초록 거 집어", 25: "잠깐 멈춰"},
]:
    arm.reset(4)
    work(heard)
    print("  원 위에 있는 블록:", result())
#   0.0초 '초록 블록 옮겨 줘' → 집기 초록
#   원 위에 있는 블록: ['초록']
#   0.0초 '그거 옮겨' → 되묻기 빨간 블록인가요, 초록 블록인가요?
#   1.0초 '아 빨간 거' → 집기 빨간
#   원 위에 있는 블록: ['빨간']
#   0.0초 '초록 거 집어' → 집기 초록
#   1.2초 '잠깐 멈춰' → 멈춤
#   원 위에 있는 블록: 없음
