"""조명, 색, 카메라를 흔들어 같은 일을 여러 모습으로 보여 준다."""
class Vary:
    def __init__(self, arm):
        self.m = m = arm.model
        self.light, self.angle, self.color = (
            m.light_diffuse.copy(),
            m.light_dir.copy(),
            m.mat_rgba.copy(),
        )
        self.cam, self.glow, self.paint = (
            m.cam_pos.copy(),
            m.vis.headlight.ambient.copy(),
            m.geom_rgba.copy(),
        )
        self.mat, self.block = m.material("mat").id, m.geom("block").id

    def back(self):
        """처음 모습으로 되돌린다."""
        m = self.m
        m.light_diffuse[:], m.light_dir[:], m.mat_rgba[:] = self.light, self.angle, self.color
        m.cam_pos[:], m.vis.headlight.ambient[:], m.geom_rgba[:] = self.cam, self.glow, self.paint

    def shuffle(self, rng, light=1, color=1, camera=1):
        """0이면 그대로 두고 1이면 크게 흔든다."""
        self.back()
        m = self.m
        m.light_diffuse[:] *= rng.uniform(1 - 0.7 * light, 1 + 0.6 * light)       # 밝기
        m.vis.headlight.ambient[:] *= rng.uniform(1 - 0.4 * light, 1 + 0.4 * light)
        m.light_dir[0, :2] += rng.normal(0, 0.2, 2) * light                       # 그림자가 지는 방향
        m.mat_rgba[self.mat, :3] = 1 - color * rng.uniform(0, 0.5, 3)             # 책상 색
        m.geom_rgba[self.block, :3] *= rng.uniform(1 - 0.25 * color, 1, 3)        # 블록 색
        m.cam_pos[:] += rng.normal(0, 0.008, m.cam_pos.shape) * camera            # 카메라 자리(8mm쯤)
