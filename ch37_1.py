import torch
from arm import Arm
from clock import clock

arm, policy = Arm(), torch.load("eye.pt", weights_only=False).eval()
arm.reset(0)
seen = policy.see(arm)
print("화면 두 장 준비:", clock(lambda: policy.see(arm)))
print("신경망 계산    :", clock(lambda: policy.act(seen)))
print("로봇에 명령    :", clock(lambda: arm.step(arm.data.ctrl)))
# 화면 두 장 준비: 가운데 98.3ms, 느릴 때 102.8ms
# 신경망 계산    : 가운데 3.8ms, 느릴 때 4.3ms
# 로봇에 명령    : 가운데 0.1ms, 느릴 때 0.1ms
