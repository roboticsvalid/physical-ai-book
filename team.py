"""정책 여러 개의 답을 평균 내고, 얼마나 갈리는지 잰다."""
import numpy as np
from bc import Policy

class Team:
    def __init__(self, data, size=5, chunk=20, steps=3000):
        self.members = [Policy(*data, chunk=chunk, seed=k) for k in range(size)]
        for member in self.members:
            member.fit(steps)
        self.doubt = 0.0   # 마지막으로 물었을 때 의견이 갈린 정도(라디안)

    def act(self, obs):
        answers = np.array([member.act(obs) for member in self.members])
        self.doubt = answers.std(axis=0).mean()
        return answers.mean(axis=0)
