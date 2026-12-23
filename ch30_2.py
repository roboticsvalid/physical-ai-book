import json
import numpy as np
import torch
from ear import WORDS, Ear, read
from two import COLORS

data = np.load("data/two.npz")
print("아는 단어:", WORDS)
print("문장 번호:", read("초록 블록 옮겨 줘"))
policy = Ear(
    *(data[k] for k in ("things", "obs", "act", "eps")), colors=json.load(open("data/two_colors.json"))
)
print("마지막 손실:", round(policy.fit(10000), 3))
torch.save(policy, "ear.pt")

four = torch.tensor([[0, 0, 0, *rgb] for rgb in COLORS.values()])[None]      # 네 가지 색을 나란히 놓고
print("말에 따라 고르는 정도        ", *COLORS)
for say in ["빨간 블록을 원에 놓아", "노란 것", "초록", "주황 블록 옮겨 줘", "그 블록을 옮겨"]:
    pick = policy.choose(four, torch.tensor([read(say)]))[0]
    print(f"{say:14s}", *(f"{p:5.0%}" for p in pick.tolist()))
# 아는 단어: ['것', '것을', '노란', '놓아', '블록', '블록을', '빨간', '옮겨', '원에', '저기', '좀',
#    '줘', '집어', '초록', '파란']
# 문장 번호: [14, 5, 8, 12, 0, 0, 0, 0]
# 마지막 손실: 0.02
# 말에 따라 고르는 정도         빨간 초록 파란 노란
# 빨간 블록을 원에 놓아    100%    0%    0%    0%
# 노란 것              1%    2%    0%   98%
# 초록                0%   86%    0%   14%
# 주황 블록 옮겨 줘        7%   45%   15%   32%
# 그 블록을 옮겨          1%   28%   42%   29%
