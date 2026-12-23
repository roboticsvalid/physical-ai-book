import numpy as np
from PIL import Image
from arm import HOME, Arm

arm = Arm()
arm.reset(seed=0)
frames = []
for t in range(60):                                          # 3초
    action = HOME + 0.5 * np.sin(t / 60 * 2 * np.pi) * np.array([1, 0.6, -0.6, 0, 1.5, 0.6])
    arm.step(action)
    frames.append(Image.fromarray(arm.image("front", (240, 320))))
frames[0].save("dance.gif", save_all=True, append_images=frames[1:], duration=50, loop=0)
print("장면", len(frames), "장, 손끝 높이", round(arm.tip()[2] * 100, 1), "cm")
# 장면 60 장, 손끝 높이 5.8 cm
