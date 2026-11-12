"""CPU-only camera geometry used by Part 1 preparation and its diagnostics."""
import numpy as np
from scipy.spatial.transform import Rotation


def split_for_index(index):
    return 'test' if index % 10 == 5 else 'val' if index % 10 == 8 else 'train'


def camera_from_record(record, width, height):
    """Course JSON: normalized intrinsics and xyzw camera-to-world quaternion."""
    K = np.array([[record['fx'] * width, 0, record['cx'] * width],
                  [0, record['fy'] * height, record['cy'] * height], [0, 0, 1.]])
    c2w = np.eye(4)
    c2w[:3, :3] = Rotation.from_quat(record['cam_quat']).as_matrix()
    c2w[:3, 3] = record['cam_trans']
    validate_camera(K, c2w)
    return K, c2w


def validate_camera(K, c2w):
    K, c2w = np.asarray(K), np.asarray(c2w)
    if K.shape != (3, 3) or c2w.shape != (4, 4):
        raise ValueError('Invalid camera matrix shape')
    if not (np.isfinite(K).all() and np.isfinite(c2w).all()):
        raise ValueError('Non-finite camera')
    if min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0, 0, 1]):
        raise ValueError('Invalid pinhole intrinsics')
    R = c2w[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5):
        raise ValueError('Camera rotation is not a proper rotation')
    if not np.allclose(c2w[3], [0, 0, 0, 1]):
        raise ValueError('Invalid homogeneous camera')


def fundamental_from_cameras(K1, c2w1, K2, c2w2):
    relative = np.linalg.inv(c2w2) @ c2w1
    x, y, z = relative[:3, 3]
    tx = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.linalg.inv(K2).T @ tx @ relative[:3, :3] @ np.linalg.inv(K1)


def sampson_pixels(p, q, F):
    p = np.column_stack([p, np.ones(len(p))])
    q = np.column_stack([q, np.ones(len(q))])
    fp, fq = p @ F.T, q @ F
    denom = np.sqrt(fp[:, 0] ** 2 + fp[:, 1] ** 2 + fq[:, 0] ** 2 + fq[:, 1] ** 2)
    return abs(np.sum(q * fp, axis=1)) / np.maximum(denom, 1e-15)


def centered_undistortion(K, distortion, size):
    """Keep original pixel grid, center principal point, and remove invalid borders.

    Focal length is minimally increased if needed until every output sample has
    bilinear support in the source. This is a calibrated field-of-view crop, not
    a resolution reduction. Return the exact mapping and new intrinsics.
    """
    import cv2
    width, height = size
    candidate, _ = cv2.getOptimalNewCameraMatrix(
        K, distortion, size, 0.0, size, centerPrincipalPoint=True)
    candidate[0, 2], candidate[1, 2] = width / 2, height / 2
    for _ in range(100):
        mx, my = cv2.initUndistortRectifyMap(K, distortion, np.eye(3), candidate, size, cv2.CV_32FC1)
        valid = (mx >= 0) & (my >= 0) & (mx < width - 1) & (my < height - 1)
        if valid.all():
            return candidate, mx, my
        candidate[0, 0] *= 1.001
        candidate[1, 1] *= 1.001
    raise ValueError('Could not construct fully valid centered undistortion')
