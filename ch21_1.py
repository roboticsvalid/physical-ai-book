import numpy as np
from stable_baselines3 import PPO
from gymarm import Reach

def test(model, episodes=50):
    env, gaps = Reach(seed=99), []
    for _ in range(episodes):
        look, _ = env.reset()
        for _ in range(40):
            look, _, _, _, info = env.step(model.predict(look, deterministic=True)[0])
        gaps.append(info["gap"] * 1000)
    return np.median(gaps), np.mean(np.array(gaps) < 10)

model = PPO(
    "MlpPolicy", Reach(), n_steps=1024, batch_size=256, gamma=0.95, learning_rate=1e-3, seed=0,
    device="cpu",
)
print("배우기 전: 남은 거리 {:.0f}mm, 1cm 안 {:.0%}".format(*test(model)))
for k in range(1, 5):
    model.learn(20000, reset_num_timesteps=False)
    print(f"{k * 20000}걸음 뒤: " + "남은 거리 {:.1f}mm, 1cm 안 {:.0%}".format(*test(model)))
model.save("data/reach")
# 배우기 전: 남은 거리 73mm, 1cm 안 0%
# 20000걸음 뒤: 남은 거리 10.9mm, 1cm 안 48%
# 40000걸음 뒤: 남은 거리 6.0mm, 1cm 안 78%
# 60000걸음 뒤: 남은 거리 3.4mm, 1cm 안 100%
# 80000걸음 뒤: 남은 거리 2.7mm, 1cm 안 100%
