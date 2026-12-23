from lerobot.datasets.lerobot_dataset import LeRobotDataset

data = LeRobotDataset("local/pick_block", root="data/pick_block")
print("에피소드", data.num_episodes, "프레임", len(data), "빠르기", data.fps)
item = data[130]
for key in ["observation.images.front", "observation.state", "action"]:
    print(key, tuple(item[key].shape))
print("에피소드 번호", int(item["episode_index"]), "시각", round(float(item["timestamp"]), 2), "초")
print("시킨 일:", item["task"])
# 에피소드 60 프레임 5880 빠르기 20
# observation.images.front (3, 96, 128)
# observation.state (6,)
# action (6,)
# 에피소드 번호 1 시각 1.6 초
# 시킨 일: Pick up the red block and place it on the blue circle.
