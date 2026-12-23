import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("so101/table.xml")
for i in range(model.nu):                                    # 모터 수만큼
    low, high = np.degrees(model.actuator_ctrlrange[i])      # 라디안을 도로 바꾼다
    print(f"{i} {model.actuator(i).name:14s} {low:5.0f}도 ~ {high:4.0f}도")
print("팔 전체 무게:", round(model.body_subtreemass[model.body('base').id], 2), "kg")
# 0 shoulder_pan    -110도 ~  110도
# 1 shoulder_lift   -100도 ~  100도
# 2 elbow_flex       -97도 ~   97도
# 3 wrist_flex       -95도 ~   95도
# 4 wrist_roll      -157도 ~  163도
# 5 gripper          -10도 ~  100도
# 팔 전체 무게: 0.65 kg
