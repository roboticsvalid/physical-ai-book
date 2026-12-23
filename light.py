"""PyTorch 없이 ONNX 파일로 도는 정책. rollout.py에서 그대로 쓸 수 있다."""
import numpy as np
import onnxruntime as ort

class Light:
    def __init__(self, file, middle, width, threads=1):
        option = ort.SessionOptions()
        option.intra_op_num_threads = threads
        self.net = ort.InferenceSession(file, option)
        self.middle, self.width = middle, width                  # 명령의 평균과 폭

    def see(self, arm):
        both = np.stack([arm.image("front"), arm.image("wrist_cam")]).transpose(0, 3, 1, 2)
        return both[None], arm.state()[None].astype(np.float32)

    def act(self, seen):
        chunk = self.net.run(None, {"images": seen[0], "state": seen[1]})[0][0]
        return chunk * self.width + self.middle
