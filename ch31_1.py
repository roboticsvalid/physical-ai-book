from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

c = SmolVLAConfig()
side = c.resize_imgs_with_padding[0] // 16                       # 한 변에 놓이는 조각 수
print("자른 조각:", side * side, "→ 합친 조각:", side * side // 4 ** 2)
print("카메라 두 대 + 문장(최대) + 관절:", 2 * side * side // 16 + c.tokenizer_max_length + 1)
print("명령 묶음:", c.chunk_size, "개, 다듬는 걸음:", c.num_steps)
print("VLM에서 쓰는 층:", c.num_vlm_layers, "행동 전문가의 폭:", c.expert_width_multiplier, "배")
print("움직이는 쪽만 학습:", c.train_expert_only, "화면 읽는 쪽 얼리기:", c.freeze_vision_encoder)
# 자른 조각: 1024 → 합친 조각: 64
# 카메라 두 대 + 문장(최대) + 관절: 177
# 명령 묶음: 50 개, 다듬는 걸음: 10
# VLM에서 쓰는 층: 16 행동 전문가의 폭: 0.75 배
# 움직이는 쪽만 학습: True 화면 읽는 쪽 얼리기: True
