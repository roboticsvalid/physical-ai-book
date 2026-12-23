from lerobot.datasets.lerobot_dataset import LeRobotDataset
from record_two import record

record("data/two_small", 2)
data = LeRobotDataset("local/two_blocks", root="data/two_small")
for episode in range(data.num_episodes):
    item = data[data.meta.episodes[episode]["dataset_from_index"]]
    print(episode, tuple(item["observation.images.front"].shape), item["task"])
# 0 (3, 240, 320) Pick up the red block and place it on the blue circle.
# 1 (3, 240, 320) Pick up the green block and place it on the blue circle.
# 2 (3, 240, 320) Move the red cube to the blue circle.
# 3 (3, 240, 320) Move the green cube to the blue circle.
