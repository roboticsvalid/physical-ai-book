from pathlib import Path
import numpy as np
import onnx
import torch
from onnxruntime.quantization import quantize_dynamic
from arm import Arm
from clock import clock
from light import Light
from rollout import score

model = onnx.load("eye.onnx")
del model.graph.value_info[:]   # 줄이는 도구가 헷갈려 하는 중간 기록을 지운다
onnx.save(model, "eye_plain.onnx")
quantize_dynamic("eye_plain.onnx", "eye_int8.onnx")

torch.set_num_threads(1)
policy, arm = torch.load("eye.pt", weights_only=False).eval(), Arm()
arm.reset(0)
middle, width = policy.my.numpy(), policy.sy.numpy()
team = {
    "PyTorch": policy,
    "ONNX": Light("eye.onnx", middle, width),
    "ONNX 8비트": Light("eye_int8.onnx", middle, width),
}
size = {"PyTorch": "eye.pt", "ONNX": "eye.onnx", "ONNX 8비트": "eye_int8.onnx"}
base = policy.act(policy.see(arm))
for name, brain in team.items():
    seen = brain.see(arm)
    off = np.degrees(np.abs(brain.act(seen) - base).max())
    print(f"{name}: {clock(lambda: brain.act(seen))}, {Path(size[name]).stat().st_size / 1e6:.1f}MB, "
          f"답의 차이 {off:.2f}도, 성공률 {score(brain, 10):.0%}")
# PyTorch: 가운데 3.7ms, 느릴 때 3.9ms, 3.0MB, 답의 차이 0.00도, 성공률 72%
# ONNX: 가운데 2.4ms, 느릴 때 2.5ms, 3.2MB, 답의 차이 0.00도, 성공률 74%
# ONNX 8비트: 가운데 7.6ms, 느릴 때 8.9ms, 1.4MB, 답의 차이 0.40도, 성공률 64%
