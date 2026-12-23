"""두 블록 책상의 시범을 문장과 함께 저장한다. python record_two.py 60"""
import shutil
import sys
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from arm import FPS
from expert import plan
from record import look
from two import TwoArm

SAY = {
    "빨간": [
        "Pick up the red block and place it on the blue circle.",
        "Move the red cube to the blue circle.",
    ],
    "초록": [
        "Pick up the green block and place it on the blue circle.",
        "Move the green cube to the blue circle.",
    ],
}

def features(size):
    image = {"dtype": "video", "shape": (*size, 3), "names": ["height", "width", "channels"]}
    motor = {"dtype": "float32", "shape": (6,), "names": None}
    return {
        "observation.images.front": image,
        "observation.images.wrist": image,
        "observation.state": motor,
        "action": motor,
    }

def record(root, layouts, size=(240, 320)):
    """배치마다 빨간 블록 한 번, 초록 블록 한 번. 문장은 두 가지를 번갈아 쓴다."""
    shutil.rmtree(root, ignore_errors=True)
    data = LeRobotDataset.create(
        "local/two_blocks", fps=FPS, features=features(size), root=root, robot_type="so101_sim"
    )
    arm = TwoArm()
    arm.size = size
    for number in range(layouts):
        for color in SAY:
            arm.reset(1000 + number, color)
            for action in plan(arm):
                data.add_frame(
                    {**look(arm), "action": action.astype(np.float32), "task": SAY[color][number % 2]}
                )
                arm.step(action)
            if arm.success():
                data.save_episode()
            else:
                data.clear_episode_buffer()
    data.finalize()
    return data

if __name__ == "__main__":
    data = record("data/two_blocks", int(sys.argv[1]) if len(sys.argv) > 1 else 60)
    print("에피소드", data.num_episodes, "문장", list(data.meta.tasks.index))
