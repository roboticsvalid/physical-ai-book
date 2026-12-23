"""시범을 르로봇 데이터셋으로 저장한다. python record.py 60"""
import shutil
import sys
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from arm import FPS, JOINTS, Arm
from expert import plan

TASK = "Pick up the red block and place it on the blue circle."

def features(size=(96, 128)):
    """한 순간에 무엇을 적을지: 화면 두 개, 관절 각도 6개, 명령 6개."""
    image = {"dtype": "video", "shape": (*size, 3), "names": ["height", "width", "channels"]}
    motor = {"dtype": "float32", "shape": (6,), "names": JOINTS}
    return {"observation.images.front": image, "observation.images.wrist": image,
            "observation.state": motor, "action": motor}

def look(arm):
    """정책이 볼 것을 르로봇이 쓰는 이름으로 모은다."""
    return {
        "observation.images.front": arm.image("front"),
        "observation.images.wrist": arm.image("wrist_cam"),
        "observation.state": arm.state().astype(np.float32),
    }

def record(root, episodes, first_seed=1000):
    shutil.rmtree(root, ignore_errors=True)
    data = LeRobotDataset.create(
        "local/pick_block", fps=FPS, features=features(), root=root, robot_type="so101_sim"
    )
    arm, seed = Arm(), first_seed
    while data.num_episodes < episodes:
        arm.reset(seed)
        seed += 1
        for action in plan(arm):
            data.add_frame({**look(arm), "action": action.astype(np.float32), "task": TASK})
            arm.step(action)
        if arm.success():
            data.save_episode()
        else:
            data.clear_episode_buffer()                      # 실패한 시범은 버린다
    data.finalize()                                          # 남은 것을 파일에 다 적고 닫는다
    return data

if __name__ == "__main__":
    data = record("data/pick_block", int(sys.argv[1]) if len(sys.argv) > 1 else 60)
    print("에피소드", data.num_episodes, "프레임", data.num_frames)
