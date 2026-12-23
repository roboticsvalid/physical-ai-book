import mujoco
import numpy as np
from arm import HOME, JOINTS, Arm

arm = Arm()
arm.reset(seed=0)
before = arm.tip()
for j in range(5):
    arm.data.qpos[:6] = HOME
    arm.data.qpos[j] += np.radians(1)
    mujoco.mj_forward(arm.model, arm.data)
    dx, dy, dz = (arm.tip() - before) * 1000
    print(f"{JOINTS[j]:14s} 앞 {dx:+5.1f}mm  옆 {dy:+5.1f}mm  위 {dz:+5.1f}mm")
# shoulder_pan   앞  +0.0mm  옆  -2.9mm  위  +0.1mm
# shoulder_lift  앞  -0.9mm  옆  -0.0mm  위  -2.3mm
# elbow_flex     앞  -2.1mm  옆  -0.0mm  위  -3.9mm
# wrist_flex     앞  -2.2mm  옆  -0.0mm  위  -1.5mm
# wrist_roll     앞  +0.1mm  옆  +0.2mm  위  +0.1mm
