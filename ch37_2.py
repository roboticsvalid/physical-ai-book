from pathlib import Path
import torch

policy = torch.load("eye.pt", weights_only=False).eval()
# 입력의 모양을 알려 줄 보기
example = (torch.zeros(1, 2, 3, 96, 128, dtype=torch.uint8), torch.zeros(1, 6))
torch.onnx.export(policy, example, "eye.onnx", input_names=["images", "state"], output_names=["chunk"],
                  external_data=False, verbose=False)
print(f"파일 크기 {Path('eye.onnx').stat().st_size / 1e6:.1f}MB")
print("함께 가져갈 숫자:", "평균", policy.my.numpy().round(2), "폭", policy.sy.numpy().round(2))
# 파일 크기 3.2MB
# 함께 가져갈 숫자: 평균 [ 0.03 -0.23  0.42  1.26  0.08  0.33] 폭 [0.45 0.48 0.42 0.18 0.47 0.36]
