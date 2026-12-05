"""CPU-only camera geometry used by Part 1 preparation and exported cameras."""
import numpy as np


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
