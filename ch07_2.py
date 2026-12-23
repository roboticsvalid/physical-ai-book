from lerobot.datasets.lerobot_dataset import LeRobotDataset

ahead = {"action": [i / 20 for i in range(40)]}              # 지금부터 2초 뒤까지의 명령 40개
data = LeRobotDataset("local/pick_block", root="data/pick_block", delta_timestamps=ahead)
print("시작 부분:", tuple(data[0]["action"].shape), "빈칸", int(data[0]["action_is_pad"].sum()))
print("끝 부분  :", tuple(data[90]["action"].shape), "빈칸", int(data[90]["action_is_pad"].sum()))
# 시작 부분: (40, 6) 빈칸 0
# 끝 부분  : (40, 6) 빈칸 32
