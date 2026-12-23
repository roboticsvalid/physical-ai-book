import json
from arm import JOINTS

stats = json.load(open("data/pick_block/meta/stats.json"))["action"]
for name, mean, std in zip(JOINTS, stats["mean"], stats["std"]):
    print(f"{name:14s} 평균 {mean:+.2f}  폭 {std:.2f}")
# shoulder_pan   평균 +0.02  폭 0.46
# shoulder_lift  평균 -0.18  폭 0.42
# elbow_flex     평균 +0.39  폭 0.38
# wrist_flex     평균 +1.27  폭 0.16
# wrist_roll     평균 +0.07  폭 0.48
# gripper        평균 +0.31  폭 0.34
