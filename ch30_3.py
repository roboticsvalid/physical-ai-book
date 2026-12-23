import torch
from rollout import run
from two import TwoArm

policy, arm = torch.load("ear.pt", weights_only=False), TwoArm()

def order(say, target, other, episodes=50):
    """그 말을 듣고 옮긴 블록을 센다."""
    count = {"맞는 블록": 0, "다른 블록": 0, "못 옮김": 0}
    policy.sentence = say
    arm.reset = lambda seed: TwoArm.reset(arm, seed, target, other)
    for seed in range(episodes):
        right = run(policy, seed, 10, arm=arm)
        arm.block = arm.where[other]                             # 다른 블록이 원에 있는지도 본다
        count["맞는 블록" if right else "다른 블록" if arm.success() else "못 옮김"] += 1
    print(f"[{target}, {other}] {say} → {count}")

order("빨간 블록을 원에 놓아", "빨간", "파란")
order("파란 블록을 원에 놓아", "파란", "빨간")
order("저기 노란 것 좀 원에 옮겨 줘", "노란", "빨간")              # 처음 듣는 문장
order("초록 블록 옮겨 줘", "초록", "노란")                        # 처음 보는 짝
order("노란 블록 옮겨 줘", "노란", "초록")
order("주황 블록을 원에 놓아", "빨간", "파란")                     # 모르는 단어
# [빨간, 파란] 빨간 블록을 원에 놓아 → {'맞는 블록': 47, '다른 블록': 0, '못 옮김': 3}
# [파란, 빨간] 파란 블록을 원에 놓아 → {'맞는 블록': 49, '다른 블록': 0, '못 옮김': 1}
# [노란, 빨간] 저기 노란 것 좀 원에 옮겨 줘 → {'맞는 블록': 48, '다른 블록': 0, '못 옮김': 2}
# [초록, 노란] 초록 블록 옮겨 줘 → {'맞는 블록': 47, '다른 블록': 0, '못 옮김': 3}
# [노란, 초록] 노란 블록 옮겨 줘 → {'맞는 블록': 48, '다른 블록': 0, '못 옮김': 2}
# [빨간, 파란] 주황 블록을 원에 놓아 → {'맞는 블록': 0, '다른 블록': 2, '못 옮김': 48}
