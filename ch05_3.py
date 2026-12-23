import numpy as np
from arm import Arm
from rule import pick_at
from spot import find, red
from two import TwoArm

def test(name, arm, change, episodes=50):
    wins = 0
    for seed in range(episodes):
        arm.reset(seed)
        image = change(arm)
        spot = find(arm, image=image)
        wins += spot is not None and pick_at(arm, spot)
    print(f"{name}: {wins}/{episodes}")

def pushed(arm, cm):
    """카메라가 밀렸는데 로봇은 모른다. 밀린 자리에서 찍은 화면을 돌려준다."""
    cam = arm.model.camera("front").id
    arm.data.cam_xpos[cam, 1] += cm / 100
    image = arm.image("front", (240, 320))
    arm.data.cam_xpos[cam, 1] -= cm / 100
    return image

arm, both = Arm(), TwoArm()
shot = lambda a: a.image("front", (240, 320))

def painted(arm):
    """옆에 있는 초록 블록을 비슷한 빨강으로 칠하고 찍는다."""
    name = "green" if arm.where["초록"] == arm.places[1] else "block"
    arm.model.geom(name).rgba[:3] = [0.85, 0.25, 0.2]
    return shot(arm)

test("그대로", arm, shot)
for cm in [0.5, 1, 2]:
    test(f"카메라가 {cm}cm 밀림", arm, lambda a: pushed(a, cm))
test("빨간 물건이 하나 더", both, painted)
arm.model.light_diffuse[:] = [0.9, 0.25, 0.2]
arm.model.vis.headlight.ambient[:] = [0.7, 0.3, 0.25]
test("붉은 조명", arm, shot)
# 그대로: 50/50
# 카메라가 0.5cm 밀림: 50/50
# 카메라가 1cm 밀림: 22/50
# 카메라가 2cm 밀림: 0/50
# 빨간 물건이 하나 더: 0/50
# 붉은 조명: 0/50
