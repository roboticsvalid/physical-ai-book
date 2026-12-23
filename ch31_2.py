import torch
from lerobot.policies.smolvla.modeling_smolvla import pad_vector

state = torch.tensor([[0.1, -1.2, 1.2, 1.0, 0.0, 0.3]])
print(tuple(state.shape), "→", tuple(pad_vector(state, 32).shape))
print(pad_vector(state, 32)[0, :8].numpy().round(1))
# (1, 6) → (1, 32)
# [ 0.1 -1.2  1.2  1.   0.   0.3  0.   0. ]
