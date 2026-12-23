import mujoco
from PIL import Image

model = mujoco.MjModel.from_xml_path("so101/table.xml")      # 로봇과 책상의 설계도를 읽는다
data = mujoco.MjData(model)                                  # 지금 상태(각도, 속도, 위치)를 담는 곳
mujoco.mj_forward(model, data)                               # 상태에 맞춰 각 부품의 위치를 계산한다

renderer = mujoco.Renderer(model, 480, 640)                  # 480x640 화면을 준비한다
renderer.update_scene(data, camera="front")
Image.fromarray(renderer.render()).save("hello_arm.png")     # 렌더링한 화면을 사진으로 저장한다
print("관절", model.nu, "개, 부품", model.nbody, "개, 카메라", model.ncam, "대")
# 관절 6 개, 부품 10 개, 카메라 3 대
