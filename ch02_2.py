import mujoco

model = mujoco.MjModel.from_xml_path("so101/table.xml")
data = mujoco.MjData(model)
data.ctrl[2] = -0.8                                          # 팔꿈치(2번)의 목표 각도
for tick in range(1, 81):
    mujoco.mj_step(model, data)                              # 0.005초가 흐른다
    if tick in (4, 10, 20, 40, 80):
        print(
            f"{data.time:.2f}초: 목표 -0.80, 지금 {data.qpos[2]:+.2f}, "
            f"모터 힘 {data.actuator_force[2]:+.2f}"
        )
# 0.02초: 목표 -0.80, 지금 -0.01, 모터 힘 -2.94
# 0.05초: 목표 -0.80, 지금 -0.07, 모터 힘 -2.94
# 0.10초: 목표 -0.80, 지금 -0.20, 모터 힘 -2.94
# 0.20초: 목표 -0.80, 지금 -0.57, 모터 힘 -2.94
# 0.40초: 목표 -0.80, 지금 -0.81, 모터 힘 +2.94
