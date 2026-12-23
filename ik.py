"""역기구학: 손끝을 원하는 위치로 보내는 관절 각도를 찾는다."""
import mujoco
import numpy as np
from arm import HOME

def solve(arm, target, turn=0.0, steps=100, soft=0.02):
    """손끝 목표 위치(m)와 집게를 돌릴 각도(라디안)를 받아 (관절 5개 각도, 남은 오차 m)를 돌려준다."""
    m, d = arm.model, mujoco.MjData(arm.model)            # 진짜 팔은 두고 연습용 사본에서 푼다
    d.qpos[:5] = HOME[:5]
    # 손끝은 아래로, 집게 옆면은 turn만큼 돌려서
    want = np.array([[0, 0, -1], [-np.sin(turn), np.cos(turn), 0]])
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(steps):
        mujoco.mj_forward(m, d)
        axes = d.site_xmat[arm.site].reshape(3, 3).T
        gap = target - d.site_xpos[arm.site]              # 위치가 모자란 만큼
        twist = np.cross(axes[0], want[0]) + np.cross(axes[1], want[1])   # 방향이 틀어진 만큼
        mujoco.mj_jacSite(m, d, jp, jr, arm.site)         # 관절을 조금 돌릴 때 손끝이 움직이는 표
        J = np.vstack([jp, soft * jr])[:, :5]
        d.qpos[:5] += J.T @ np.linalg.solve(
            J @ J.T + 1e-6 * np.eye(6), np.concatenate([gap, soft * twist])
        )
        d.qpos[:5] = np.clip(d.qpos[:5], *m.jnt_range[:5].T)
    mujoco.mj_forward(m, d)
    return d.qpos[:5].copy(), float(np.linalg.norm(target - d.site_xpos[arm.site]))
