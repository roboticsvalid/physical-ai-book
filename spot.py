"""카메라 화면에서 빨간 블록을 찾아 책상 위의 좌표로 바꾼다."""
import numpy as np

def red(image, gap=60):
    """빨강이 다른 두 색보다 gap 넘게 큰 칸만 True."""
    r, g, b = (image[..., i].astype(int) for i in range(3))
    return r - np.maximum(g, b) > gap

def to_table(arm, camera, col, row, size, height=0.0125):
    """화면의 (col, row)를 지나는 눈길이 height 높이와 만나는 (x, y)를 구한다."""
    cam = arm.model.camera(camera).id
    focal = size[0] / 2 / np.tan(np.radians(arm.model.cam_fovy[cam]) / 2)  # 화각을 칸 단위의 초점거리로
    ray = np.array([col + 0.5 - size[1] / 2, size[0] / 2 - row - 0.5, -focal])  # 카메라가 보는 방향
    turn = arm.data.cam_xmat[cam].reshape(3, 3)   # 카메라가 돌아가 있는 만큼
    start, way = arm.data.cam_xpos[cam], turn @ ray
    return (start + way * (height - start[2]) / way[2])[:2]

def find(arm, camera="front", size=(240, 320), image=None):
    """빨간 칸의 가운데를 책상 좌표로 돌려준다. 없으면 None."""
    rows, cols = np.nonzero(red(arm.image(camera, size) if image is None else image))
    return to_table(arm, camera, cols.mean(), rows.mean(), size) if len(rows) > 10 else None
