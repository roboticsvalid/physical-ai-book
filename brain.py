"""르로봇으로 학습한 정책을 rollout.py에서 쓰게 이어 준다. ACT, 확산, SmolVLA 모두 같다."""
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from record import TASK, look

class Brain:
    def __init__(self, folder, device="cpu", names=None, task=TASK):
        kind = PreTrainedConfig.from_pretrained(folder).type
        self.net = get_policy_class(kind).from_pretrained(folder).to(device).eval()
        self.before, self.after = make_pre_post_processors(
            self.net.config,
            pretrained_path=folder,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.names, self.task = names or {}, task   # names: 카메라 이름이 다른 모델을 쓸 때의 대응표

    def see(self, arm):
        seen = {"task": self.task}
        for key, value in look(arm).items():
            value = torch.tensor(value.copy())
            image = value.ndim == 3
            seen[self.names.get(key, key)] = value.permute(2, 0, 1) / 255 if image else value
        return seen

    @torch.no_grad()
    def act(self, seen):
        chunk = self.net.predict_action_chunk(self.before(seen))[0]
        return self.after(chunk).cpu().numpy()
