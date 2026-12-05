"""Deterministic spatial coverage and ordering of training-only camera IDs.

Reference-assisted selection is explicit. Only the resulting image IDs and
order enter reconstruction; these camera matrices are never model inputs.
"""
import numpy as np


ALGORITHM = "training-camera-minimax-coverage-and-short-tour-v1"


def select_spatial(poses, count):
    """Cover camera position and viewing direction, then traverse nearby views."""
    ids = sorted(poses)
    matrices = np.asarray([poses[k] for k in ids], dtype=np.float64)
    if not 3 <= count < len(ids) or matrices.shape != (len(ids), 4, 4):
        raise ValueError("Spatial selection requires valid training cameras and a fixed smaller budget.")
    if not np.isfinite(matrices).all():
        raise ValueError("Nonfinite sampling cameras.")
    centers, forward = matrices[:, :3, 3], matrices[:, :3, 2]
    center = centers.mean(0)
    scale = float(np.sqrt(np.mean(np.sum((centers - center) ** 2, axis=1))))
    if scale < 1e-10:
        raise ValueError("Camera centers do not support spatial sampling.")
    # A fixed dimensionless metric balances position coverage with direction.
    features = np.concatenate(((centers - center) / scale, 0.5 * forward), axis=1)
    distances = np.linalg.norm(features[:, None] - features[None], axis=2)
    selected = [0]
    nearest = distances[:, 0].copy()
    for _ in range(count - 1):
        nearest[selected] = -1
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, distances[:, index])
    # Refine the covering radius using only training-camera geometry. Keep the
    # anchor fixed; mean squared coverage breaks equal-radius ties.
    swaps = 0
    while True:
        current = distances[:, selected].min(1)
        best = (float(current.max()), float(np.mean(current ** 2)))
        move = None
        for slot in range(1, count):
            other = selected[:slot] + selected[slot+1:]
            candidate = np.minimum(distances[:, other].min(1)[:, None], distances)
            radius, mean = candidate.max(0), np.mean(candidate ** 2, axis=0)
            for index in range(len(ids)):
                if index in selected:
                    continue
                if radius[index] < best[0] - 1e-12 or (
                        abs(radius[index] - best[0]) <= 1e-12 and mean[index] < best[1] - 1e-12):
                    best, move = (float(radius[index]), float(mean[index])), (slot, index)
        if move is None:
            break
        selected[move[0]] = move[1]
        swaps += 1
    # Deterministic nearest-neighbor tour followed by improving 2-opt moves.
    order, remaining = [selected[0]], set(selected[1:])
    while remaining:
        index = min(remaining, key=lambda j: (distances[order[-1], j], ids[j]))
        order.append(index)
        remaining.remove(index)
    while True:
        improvement, move = 1e-12, None
        for a in range(1, count - 1):
            for b in range(a + 1, count):
                prev, first, last, after = order[a-1], order[a], order[b], order[(b+1) % count]
                gain = distances[prev, first] + distances[last, after] - distances[prev, last] - distances[first, after]
                if gain > improvement:
                    improvement, move = gain, (a, b)
        if move is None:
            break
        a, b = move
        order[a:b+1] = reversed(order[a:b+1])
    if ids[order[-1]] < ids[order[1]]:
        order = order[:1] + list(reversed(order[1:]))
    selected_ids = [ids[i] for i in order]
    coverage = distances[:, order].min(1)
    return selected_ids, {
        "algorithm": ALGORITHM, "candidate_count": len(ids), "selected_count": count,
        "candidate_ids": ids, "anchor_id": ids[0], "camera_center_rms": scale,
        "metric": "Euclidean distance in [center/RMS, 0.5*unit_forward] coordinates",
        "selection": "Farthest-point initialization then improving minimax coverage swaps; mean squared coverage breaks ties; first training ID stays fixed",
        "coverage_swap_count": swaps,
        "ordering": "Nearest-neighbor cycle plus deterministic improving 2-opt; anchor remains first",
        "coverage_distance_max": float(coverage.max()),
        "coverage_distance_mean": float(coverage.mean()),
        "reference_pose_use": "Training-image sampling and order only; never reconstruction or restoration conditioning",
        "test_camera_use": False, "test_rgb_use": False, "seed": 42,
    }


def coverage_statistics(poses, selected):
    """Measure coverage and consecutive viewing changes without model scoring."""
    ids = sorted(poses)
    cameras = np.asarray([poses[k] for k in ids], dtype=float)
    indices = [ids.index(k) for k in selected]
    centers, forward = cameras[:, :3, 3], cameras[:, :3, 2]
    scale = np.sqrt(np.mean(np.sum((centers - centers.mean(0)) ** 2, axis=1)))
    features = np.concatenate(((centers - centers.mean(0)) / scale, .5 * forward), axis=1)
    distances = np.linalg.norm(features[:, None] - features[None, indices], axis=2)
    directions = forward[indices]
    angles = np.degrees(np.arccos(np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1, 1)))
    return {"count": len(selected), "coverage_distance_max": float(distances.min(1).max()),
            "coverage_distance_mean": float(distances.min(1).mean()),
            "consecutive_forward_angle_median_deg": float(np.median(angles)),
            "consecutive_forward_angle_max_deg": float(angles.max()),
            "consecutive_forward_angles_deg": angles.tolist()}
