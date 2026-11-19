"""Read-only enforcement of imported holdouts and versioned training selections."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import math

PART2 = Path(__file__).resolve().parent
DATA = PART2.parent / "data"
SCENES = {
    "waymo-405841": DATA / "405841" / "FRONT" / "rgb",
    "dl3dv-2": DATA / "DL3DV-2" / "rgb",
    "re10k-1": DATA / "Re10k-1" / "images",
}

SELECTION_PROTOCOL_ID = "icv-fixed-holdout-rgb-path-v2"
UNIFORM_SELECTION_PROTOCOL_ID = "icv-fixed-holdout-uniform-stride-v1"
SPARSE_SELECTION_PROTOCOLS = {"overlap": SELECTION_PROTOCOL_ID,
                              "uniform": UNIFORM_SELECTION_PROTOCOL_ID}
DEFAULT_SPARSE_SELECTION = "uniform"
FULL_SELECTIONS = ("all", "unique")
UNIQUE_FULL_SELECTION_PROTOCOL_ID = "icv-fixed-holdout-uniform-unique-full-v1"
GROUP_NAMES = ("full_train_ids", "sparse_train_ids", "val_ids", "test_ids", "excluded_ids")
EVALUATION_SPLITS = {"validation": "val_ids", "test": "test_ids"}


@dataclass(frozen=True)
class DatasetPolicy:
    frame_count: int
    image_prefix: str
    image_digits: int
    first_number: int
    sparse_stride: int
    train_count: int
    val_count: int
    test_count: int
    excluded_count: int
    preview_image_id: str
    source_sha256: str
    partition_sha256: str

    def image_id(self, rank):
        return f"{self.image_prefix}{rank + self.first_number:0{self.image_digits}d}"

    @property
    def sparse_budget(self):
        return (self.frame_count + self.sparse_stride - 1) // self.sparse_stride


DATASET_POLICIES = {
    "waymo-405841": DatasetPolicy(199, "", 6, 0, 10, 159, 20, 20, 0, "000095",
        "2b4d02cb664c7b66cc410debc8f0c994a9bba2e9950c23e414ce6475a68b2211", "1f1be0a32ff76f0cbb85ebc7d27788a0bb042c6069c9d082d7cd9001e3e43ed1"),
    "dl3dv-2": DatasetPolicy(306, "frame_", 5, 1, 30, 245, 30, 31, 0, "frame_00156",
        "3bf16d66d6988236c7d18ac27c1d0e6e087f0c40015f1899f89c91b4aa295551", "f30a74edb055234129437e9bca3d2f8a54d45f1b10a67b815a9dea029bdbde58"),
    "re10k-1": DatasetPolicy(279, "", 5, 0, 30, 185, 28, 28, 38, "00135",
        "2becc53104b63c572c453cd160c2172560d854df11eabfd69a49f65fb35aa6f7", "3f060ab188a37f252dd2a1c09a302df529ab7f736305c7eaebd118015a74828a"),
}


def object_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def pixel_hash(path):
    """Match the reference repository's decoded RGB8 hash, including dimensions."""
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert("RGB")
        return hashlib.sha256(b"P4_RGB8_V1\0" + struct.pack(">II", *image.size) + image.tobytes()).hexdigest()


def get_policy(dataset):
    if dataset not in DATASET_POLICIES:
        raise ValueError(f"No approved dataset policy exists for {dataset}.")
    return DATASET_POLICIES[dataset]


def normalize_groups(manifest):
    groups = {name: manifest.get(name) for name in GROUP_NAMES}
    for name, ids in groups.items():
        if not isinstance(ids, list) or any(not isinstance(i, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids):
            raise ValueError(f"{name} must contain original image filename stems.")
        if len(ids) != len(set(ids)) or (name != "excluded_ids" and not ids):
            raise ValueError(f"Invalid or duplicate IDs in {name}.")
    if not set(groups["sparse_train_ids"]) < set(groups["full_train_ids"]):
        raise ValueError("Sparse must be a strict subset of Full training.")
    partitions = [set(groups[name]) for name in ("full_train_ids", "val_ids", "test_ids", "excluded_ids")]
    if sum(map(len, partitions)) != len(set.union(*partitions)):
        raise ValueError("Train, validation, test and excluded IDs must be disjoint.")
    return groups


def derive_content_partitions(frames):
    """Keep modulo holdouts fixed; exclude only train copies of held-out pixels."""
    val = {frame["image_pixel_sha256"] for frame in frames if frame["original_index"] % 10 == 8}
    test = {frame["image_pixel_sha256"] for frame in frames if frame["original_index"] % 10 == 5}
    if val & test:
        raise ValueError("Identical decoded RGB crosses validation/test boundaries.")
    groups = {name: [] for name in ("full_train_ids", "val_ids", "test_ids", "excluded_ids")}
    for frame in frames:
        rank = frame["original_index"]
        name = "val_ids" if rank % 10 == 8 else "test_ids" if rank % 10 == 5 else (
            "excluded_ids" if frame["image_pixel_sha256"] in val | test else "full_train_ids")
        groups[name].append(frame["image_id"])
    return groups


def select_midpoint_preview(original_indices, heldout_ids):
    midpoint2 = min(original_indices.values()) + max(original_indices.values())
    return min(heldout_ids, key=lambda image_id: (abs(2 * original_indices[image_id] - midpoint2), original_indices[image_id]))


def evaluation_selection(split, dataset, evaluation_split):
    """Select one entire held-out partition and its fixed, phase-specific preview."""
    if evaluation_split not in EVALUATION_SPLITS:
        raise ValueError("evaluation_split must be validation or test.")
    policy = get_policy(dataset)
    ids = list(split[EVALUATION_SPLITS[evaluation_split]])
    indices = {policy.image_id(rank): rank for rank in range(policy.frame_count)}
    if not ids or len(ids) != len(set(ids)) or any(image_id not in indices for image_id in ids):
        raise ValueError("Evaluation requires a nonempty approved held-out partition.")
    if set(ids) & set(split["full_train_ids"]):
        raise ValueError("Evaluation frames cannot be reconstruction inputs.")
    return {"evaluation_split": evaluation_split, "eval_ids": ids,
            "preview_image_id": select_midpoint_preview(indices, ids)}


def bind_evaluation(split, dataset, evaluation_split, rgb_dir):
    """Attach evaluation routing without changing any frozen training/holdout IDs."""
    selection = evaluation_selection(split, dataset, evaluation_split)
    return {**split, **selection,
            "source_sha256": file_hash(Path(rgb_dir) / f"{selection['preview_image_id']}.png")}


def validate_manifest(manifest, dataset, *, require_lock=True):
    """Validate policy, original inventory, exact memberships and selection audit."""
    policy = get_policy(dataset)
    if manifest.get("scene") != dataset or manifest.get("selection_protocol_id") != SELECTION_PROTOCOL_ID:
        raise ValueError("Dataset or selection protocol mismatch.")
    if manifest.get("source_split_sha256") != policy.source_sha256:
        raise ValueError("The imported reference split fingerprint changed.")
    groups = normalize_groups(manifest)
    frames = manifest.get("frames")
    if not isinstance(frames, list) or len(frames) != policy.frame_count:
        raise ValueError("The complete original frame inventory is required, including exclusions.")
    for rank, frame in enumerate(frames):
        if frame.get("original_index") != rank or frame.get("image_id") != policy.image_id(rank):
            raise ValueError("Inventory ordering or original image identifiers changed.")
        for key in ("image_sha256", "image_pixel_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", str(frame.get(key, ""))):
                raise ValueError(f"Missing raw-file or decoded-RGB fingerprint: {key}")
    expected = derive_content_partitions(frames)
    if any(groups[name] != ids for name, ids in expected.items()):
        raise ValueError("Membership/order differs from the fixed-holdout exclusion policy.")
    counts = tuple(len(groups[name]) for name in expected)
    if counts != (policy.train_count, policy.val_count, policy.test_count, policy.excluded_count):
        raise ValueError("Imported train/validation/test/exclusion counts changed.")
    indices = {frame["image_id"]: frame["original_index"] for frame in frames}
    sparse = groups["sparse_train_ids"]
    if len(sparse) != policy.sparse_budget or sparse != sorted(sparse, key=indices.get):
        raise ValueError("Sparse budget or chronological ordering changed.")
    train = set(groups["full_train_ids"])
    candidates, unique_count = candidate_frames([frame for frame in frames if frame["image_id"] in train], policy.sparse_budget)
    candidate_ids = [frame["image_id"] for frame in candidates]
    audit = manifest.get("sparse_selection", {})
    if (audit.get("algorithm") != ALGORITHM or audit.get("seed") != SEED or audit.get("parameters") != PARAMETERS
            or audit.get("candidate_ids") != candidate_ids or audit.get("unique_training_images") != unique_count):
        raise ValueError("Sparse algorithm, seed, parameters or training-only candidate pool changed.")
    if not set(sparse) <= set(candidate_ids) or sparse[0] != candidate_ids[0] or sparse[-1] != candidate_ids[-1]:
        raise ValueError("Sparse path must span the complete unique candidate sequence.")
    edges = audit.get("selected_edges", [])
    if [(e.get("first"), e.get("second")) for e in edges] != list(zip(sparse, sparse[1:])):
        raise ValueError("Sparse correspondence audit does not match the selected path.")
    for edge in edges:
        if (edge["inliers"] < PARAMETERS["min_inliers"] or edge["inlier_ratio"] < PARAMETERS["min_inlier_ratio"]
                or edge["support_area_proxy"] < PARAMETERS["min_support_area"]):
            raise ValueError("A selected sparse edge fails the frozen reliability gates.")
    preview = select_midpoint_preview(indices, groups["test_ids"])
    if preview != policy.preview_image_id or manifest.get("preview_image_id") != preview:
        raise ValueError("The fixed midpoint test preview changed.")
    # Bind all audit details and raw fingerprints, not just list lengths.
    fingerprint = object_hash({"groups": groups, "frames": frames, "sparse_selection": audit})
    if require_lock and fingerprint != policy.partition_sha256:
        raise ValueError("Frozen selection/inventory fingerprint changed; explicit protocol review is required.")
    return {**groups, "preview_image_id": preview, "selection_protocol_id": SELECTION_PROTOCOL_ID,
            "partition_sha256": fingerprint}


def deduplicate_training(frames, full_ids, sparse_ids):
    """Keep one exact-RGB representative, preserving every frozen Sparse ID."""
    full, sparse = set(full_ids), set(sparse_ids)
    if not sparse < full:
        raise ValueError("Sparse must remain a strict subset of Full training.")
    groups = {}
    for frame in frames:
        if frame["image_id"] in full:
            groups.setdefault(frame["image_pixel_sha256"], []).append(frame["image_id"])
    representatives, removed = set(), {}
    for ids in groups.values():
        protected = [image_id for image_id in ids if image_id in sparse]
        if len(protected) > 1:
            raise ValueError("Frozen Sparse contains duplicate RGB; do not silently resample it.")
        representative = protected[0] if protected else ids[0]
        representatives.add(representative)
        removed.update({image_id: representative for image_id in ids if image_id != representative})
    selected = [image_id for image_id in full_ids if image_id in representatives]
    if (set(selected) | set(removed) != full or not sparse < set(selected)
            or len(selected) != len(groups)):
        raise ValueError("Exact-RGB deduplication changed the protected input inventory.")
    return selected, {"algorithm": "exact-rgb-prefer-sparse-then-earliest-v1",
                      "parent_full_count": len(full_ids), "unique_full_count": len(selected),
                      "removed_to_representative": removed}


def select_manifest(manifest, dataset, sparse_selection=DEFAULT_SPARSE_SELECTION, *, full_selection="all"):
    """Derive an approved selection without rewriting the canonical manifest."""
    if sparse_selection not in SPARSE_SELECTION_PROTOCOLS:
        raise ValueError("Sparse selection must be overlap or uniform.")
    if full_selection not in FULL_SELECTIONS:
        raise ValueError("Full selection must be all or unique.")
    if full_selection == "unique" and sparse_selection != "uniform":
        raise ValueError("The reviewed Full deduplication protocol requires frozen uniform Sparse inputs.")
    selected = validate_manifest(manifest, dataset)
    if sparse_selection == "overlap":
        return selected
    policy = get_policy(dataset)
    ids, audit = select_uniform(manifest["frames"], selected["full_train_ids"], policy.sparse_stride)
    if len(ids) != policy.sparse_budget:
        raise ValueError("Uniform selection does not match the approved view budget.")
    fingerprint = object_hash({"parent_partition_sha256": selected["partition_sha256"],
                               "selection_protocol_id": UNIFORM_SELECTION_PROTOCOL_ID,
                               "sparse_train_ids": ids, "sparse_selection": audit})
    selected = {**selected, "sparse_train_ids": ids,
                "selection_protocol_id": UNIFORM_SELECTION_PROTOCOL_ID,
                "partition_sha256": fingerprint}
    if full_selection == "all":
        return selected
    full_ids, full_audit = deduplicate_training(manifest["frames"], selected["full_train_ids"], ids)
    fingerprint = object_hash({"parent_partition_sha256": selected["partition_sha256"],
                               "selection_protocol_id": UNIQUE_FULL_SELECTION_PROTOCOL_ID,
                               "full_train_ids": full_ids, "full_training_selection": full_audit})
    return {**selected, "full_train_ids": full_ids, "full_training_selection": full_audit,
            "selection_protocol_id": UNIQUE_FULL_SELECTION_PROTOCOL_ID,
            "partition_sha256": fingerprint}


def selection_modes(protocol_id):
    """Decode immutable recorded selections without falling back to defaults."""
    if protocol_id == UNIQUE_FULL_SELECTION_PROTOCOL_ID:
        return "uniform", "unique"
    for name, value in SPARSE_SELECTION_PROTOCOLS.items():
        if value == protocol_id:
            return name, "all"
    raise ValueError("Unknown recorded training selection protocol.")


def canonical_selection(dataset, protocol_id):
    """Resolve recorded protocol IDs using immutable local inventory/holdouts."""
    selection, full_selection = selection_modes(protocol_id)
    path = Path(__file__).resolve().parent / "splits" / f"{dataset}.json"
    return select_manifest(json.loads(path.read_text(encoding="utf-8")), dataset, selection,
                           full_selection=full_selection)


def reference_audit_partition(split, dataset):
    """Require a camera audit bound to the actual approved Full selection.

    The existing audit's fingerprint binds the canonical inventory/holdouts and
    its original sparse path. Uniform sampling changes only the sparse subset;
    it does not change any image, Full support, heldout set or reference camera.
    Unique Full changes that support and requires a newly verified audit.
    """
    expected = canonical_selection(dataset, split.get("selection_protocol_id"))
    for key in (*GROUP_NAMES, "partition_sha256"):
        if split.get(key) != expected[key]:
            raise ValueError(f"Camera audit cannot be reused for altered selection data: {dataset}/{key}")
    if expected["selection_protocol_id"] == UNIQUE_FULL_SELECTION_PROTOCOL_ID:
        return expected["partition_sha256"]
    return get_policy(dataset).partition_sha256


def load_frozen_split(path, dataset, rgb_dir, *, sparse_selection=DEFAULT_SPARSE_SELECTION,
                      full_selection="all"):
    """Validate frozen hashes and derive approved ranks; never rerun RGB matching."""
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    selected = select_manifest(manifest, dataset, sparse_selection, full_selection=full_selection)
    rgb_dir = Path(rgb_dir)
    contents = {frame["image_id"]: frame["image_sha256"] for frame in manifest["frames"]}
    if {path.stem for path in rgb_dir.glob("*.png")} != set(contents):
        raise ValueError("The raw PNG inventory differs from the complete original sequence.")
    for image_id, expected in contents.items():
        if file_hash(rgb_dir / f"{image_id}.png") != expected:
            raise ValueError(f"Raw image changed since split preparation: {dataset}/{image_id}")
    return {**selected, "split_sha256": hashlib.sha256(raw).hexdigest(),
            "dataset_sha256": object_hash(contents), "source_sha256": contents[selected["preview_image_id"]]}


def validate_recorded_selection(metadata, dataset):
    split = canonical_selection(dataset, metadata.get("selection_protocol_id"))
    selection = evaluation_selection(split, dataset, metadata.get("evaluation_split"))
    setting = metadata.get("setting")
    if setting not in {"full", "sparse"}:
        raise ValueError("Recorded reconstruction setting must be full or sparse.")
    expected = {"selection_protocol_id": split["selection_protocol_id"], "partition_sha256": split["partition_sha256"],
                **selection, "input_ids": split[f"{setting}_train_ids"]}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Recorded selection policy mismatch: {dataset}/{key}")


ALGORITHM = "rgb-connected-temporal-path-v1"
UNIFORM_ALGORITHM = "original-rank-uniform-stride-v1"
SEED = 42
PARAMETERS = {
    "candidate_limit": 64, "sift_features": 1536, "lowe_ratio": 0.75,
    "ransac_pixels": 1.5, "min_inliers": 24, "min_inlier_ratio": 0.35,
    "min_support_area": 0.05, "preferred_support_area": [0.25, 0.75],
    "target_support_area": 0.50, "min_preferred_displacement": 0.015,
    "maximum_gap_multiple": 2.5, "temporal_cost_weight": 0.5,
    "redundancy_cost_weight": 2.0, "preferred_inliers": 64, "support_cost_weight": 1.0,
}


def select_uniform(frames, full_train_ids, stride):
    """Use original ranks 0, stride, ... without replacements or extra endpoints."""
    if type(stride) is not int or stride <= 0:
        raise ValueError("Uniform stride must be a positive integer.")
    selected = [frame for frame in frames if frame["original_index"] % stride == 0]
    ids = [frame["image_id"] for frame in selected]
    if not set(ids) <= set(full_train_ids):
        raise ValueError("Uniform sampling hits a held-out/excluded frame; do not substitute it silently.")
    if len({frame["image_pixel_sha256"] for frame in selected}) != len(ids):
        raise ValueError("Uniform sampling contains duplicate RGB content; explicit protocol review is required.")
    return ids, {"algorithm": UNIFORM_ALGORITHM, "offset": 0, "stride": stride,
                 "original_indices": [frame["original_index"] for frame in selected]}


def candidate_frames(frames, budget):
    """Keep earliest representatives of exact RGB duplicates, then thin uniformly."""
    import numpy as np
    unique, seen = [], set()
    for frame in frames:
        digest = frame["image_pixel_sha256"]
        if digest not in seen:
            unique.append(frame)
            seen.add(digest)
    if len(unique) < budget:
        raise ValueError("Not enough unique training images for the fixed sparse budget.")
    indices = np.rint(np.linspace(0, len(unique) - 1, min(len(unique), PARAMETERS["candidate_limit"]))).astype(int)
    return [unique[index] for index in indices], len(unique)


def extract_features(image):
    import cv2
    import numpy as np
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=PARAMETERS["sift_features"]).detectAndCompute(gray, None)
    points = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float32).reshape(-1, 2)
    return points, descriptors, gray.shape


def match_pair(first, second, pair_seed):
    """Require mutual ratio matches, robust epipolar support and spatial spread."""
    import cv2
    import numpy as np
    a, da, shape_a = first
    b, db, shape_b = second
    if da is None or db is None or min(len(da), len(db)) < PARAMETERS["min_inliers"]:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio_matches(left, right):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(left, right, k=2)
                if len(pair) == 2 and pair[0].distance < PARAMETERS["lowe_ratio"] * pair[1].distance}

    forward, reverse = ratio_matches(da, db), ratio_matches(db, da)
    matches = [(i, j) for i, j in forward.items() if reverse.get(j) == i]
    if len(matches) < PARAMETERS["min_inliers"]:
        return None
    pa = np.array([a[i] for i, _ in matches])
    pb = np.array([b[j] for _, j in matches])
    cv2.setRNGSeed(pair_seed)
    fundamental, mask = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, PARAMETERS["ransac_pixels"], 0.999)
    if fundamental is None or fundamental.shape != (3, 3) or mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    count, fraction = int(inliers.sum()), float(inliers.mean())
    if count < PARAMETERS["min_inliers"] or fraction < PARAMETERS["min_inlier_ratio"]:
        return None
    area_a = cv2.contourArea(cv2.convexHull(pa[inliers])) / math.prod(shape_a)
    area_b = cv2.contourArea(cv2.convexHull(pb[inliers])) / math.prod(shape_b)
    support = float(min(area_a, area_b))
    if support < PARAMETERS["min_support_area"]:
        return None
    na = pa[inliers] / np.array(shape_a[::-1])
    nb = pb[inliers] / np.array(shape_b[::-1])
    displacement = float(np.median(np.linalg.norm(na - nb, axis=1)) / math.sqrt(2))
    return {"mutual_matches": len(matches), "inliers": count, "inlier_ratio": fraction,
            "support_area_proxy": support, "normalized_displacement": displacement}


def select_sparse(frames, budget, image_loader):
    """Choose an exact-budget ordered path spanning the unique candidate sequence.

Hard constraints gate correspondence reliability. Soft costs balance moderate
support, motion and temporal coverage. Failure never adds images or relaxes the
hard gates. The path does not guarantee complete scene coverage or SLAM success.
"""
    import cv2
    import numpy as np
    cv2.setNumThreads(4)
    cv2.setRNGSeed(SEED)
    candidates, unique_count = candidate_frames(frames, budget)
    ids = [frame["image_id"] for frame in candidates]
    ranks = [frame["original_index"] for frame in candidates]
    features = [extract_features(image_loader(image_id)) for image_id in ids]
    ideal_gap = (ranks[-1] - ranks[0]) / (budget - 1)
    max_gap = PARAMETERS["maximum_gap_multiple"] * ideal_gap
    edges, costs = {}, {}
    tested = 0
    for j in range(1, len(ids)):
        for i in range(j):
            gap = ranks[j] - ranks[i]
            if gap > max_gap:
                continue
            tested += 1
            pair = match_pair(features[i], features[j], SEED + i * len(ids) + j)
            if pair is None:
                continue
            support, motion = pair["support_area_proxy"], pair["normalized_displacement"]
            low, high = PARAMETERS["preferred_support_area"]
            pair["outside_preferred_area"] = not low <= support <= high
            pair["low_displacement"] = motion < PARAMETERS["min_preferred_displacement"]
            cost = ((support - PARAMETERS["target_support_area"]) ** 2
                    + PARAMETERS["temporal_cost_weight"] * (gap / ideal_gap - 1) ** 2
                    + PARAMETERS["redundancy_cost_weight"] * max(0, 1 - motion / PARAMETERS["min_preferred_displacement"]) ** 2
                    + PARAMETERS["support_cost_weight"] * max(0, 1 - pair["inliers"] / PARAMETERS["preferred_inliers"]) ** 2)
            edges[i, j], costs[i, j] = pair, cost
        if j % 16 == 0:
            print(f"Matched {j + 1}/{len(ids)} candidates; {len(edges)}/{tested} reliable pairs.", flush=True)
    distances = np.full((budget + 1, len(ids)), np.inf)
    parents = np.full((budget + 1, len(ids)), -1, dtype=int)
    distances[1, 0] = 0
    for count in range(2, budget + 1):
        for (i, j), cost in costs.items():
            value = distances[count - 1, i] + cost
            if value < distances[count, j]:
                distances[count, j], parents[count, j] = value, i
    if not np.isfinite(distances[budget, -1]):
        raise ValueError(f"No reliable {budget}-view path spans the candidates; do not silently relax the protocol.")
    indices, current = [], len(ids) - 1
    for count in range(budget, 0, -1):
        indices.append(current)
        current = int(parents[count, current])
    indices.reverse()
    selected = [ids[i] for i in indices]
    selected_edges = [{"first": ids[i], "second": ids[j], "original_rank_gap": ranks[j] - ranks[i], **edges[i, j]}
                      for i, j in zip(indices, indices[1:])]
    return selected, {
        "algorithm": ALGORITHM, "seed": SEED, "parameters": PARAMETERS,
        "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        "unique_training_images": unique_count, "candidate_ids": ids,
        "candidate_feature_counts": [len(feature[0]) for feature in features],
        "pairs_tested": tested, "reliable_pairs": len(edges),
        "objective": float(distances[budget, -1]), "selected_edges": selected_edges,
        "summary": {"selected_count": budget, "first_original_rank": ranks[indices[0]],
                    "last_original_rank": ranks[indices[-1]],
                    "outside_preferred_area_edges": sum(edge["outside_preferred_area"] for edge in selected_edges),
                    "low_displacement_edges": sum(edge["low_displacement"] for edge in selected_edges)},
    }


def materialize_inputs(record, destination):
    """Write only approved training RGBs; never copy reference camera files."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for image_id in record["input_ids"]:
        image, _ = prepare_rgb(record["dataset"], Path(record["rgb_dir"]), image_id)
        image.save(destination / f"{image_id}.png")
    return destination


def raw_calibration(dataset, rgb_dir, image_id):
    """Read only calibration, never cameras.json, gt/ or other reference poses."""
    import numpy as np
    from PIL import Image
    rgb_dir = Path(rgb_dir)
    with Image.open(rgb_dir / f"{image_id}.png") as image:
        width, height = image.size
    if dataset == "waymo-405841":
        text = (rgb_dir.parent / "calib" / f"{image_id}.txt").read_text()
        values = {}
        for key in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"):
            found = re.findall(r"\b" + key + r":\s*([-+0-9.eE]+)", text)
            if len(found) != 1:
                raise ValueError(f"Missing or ambiguous calibration field: {key}")
            values[key] = float(found[0])
        distortion = [values[key] for key in ("k1", "k2", "p1", "p2", "k3")]
    else:
        values = json.loads((rgb_dir.parent / "intrinsics.json").read_text())
        values = {key: float(values[key]) * (width if key in ("fx", "cx") else height)
                  for key in ("fx", "fy", "cx", "cy")}
        distortion = [0.0] * 5
    k = np.array([[values["fx"], 0, values["cx"]], [0, values["fy"], values["cy"]], [0, 0, 1]], dtype=float)
    return k, np.array(distortion), (width, height)


def default_transform(dataset, rgb_dir, image_id):
    from PIL import Image
    with Image.open(Path(rgb_dir) / f"{image_id}.png") as image:
        width, height = image.size
    scale = min(1.0, 640 / max(width, height))
    return {"undistort": dataset == "waymo-405841",
            "resize": [max(1, round(width * scale)), max(1, round(height * scale))],
            "crop": None, "resample": "lanczos"}


def prepare_rgb(dataset, rgb_dir, image_id, transform=None):
    """The same RGB preprocessing is used for inputs and evaluation references."""
    from PIL import Image
    rgb_dir = Path(rgb_dir)
    transform = default_transform(dataset, rgb_dir, image_id) if transform is None else transform
    if not isinstance(transform, dict) or set(transform) - {"undistort", "resize", "crop", "resample"}:
        raise ValueError("Unexpected reference preprocessing fields.")
    normalized = {"undistort": transform.get("undistort", False), "resize": transform.get("resize"),
                  "crop": transform.get("crop"), "resample": transform.get("resample", "lanczos")}
    if type(normalized["undistort"]) is not bool:
        raise ValueError("undistort must be a boolean.")
    with Image.open(rgb_dir / f"{image_id}.png") as source:
        image = source.convert("RGB")
    if normalized["undistort"]:
        import cv2
        import numpy as np
        k, distortion, _ = raw_calibration(dataset, rgb_dir, image_id)
        image = Image.fromarray(cv2.undistort(np.asarray(image), k, distortion, None, k))
    filters = {name: getattr(Image.Resampling, name.upper()) for name in ("nearest", "bilinear", "bicubic", "lanczos")}
    if normalized["resample"] not in filters:
        raise ValueError("Unsupported reference resampling filter.")
    for key, count in (("resize", 2), ("crop", 4)):
        value = normalized[key]
        if value is not None and (not isinstance(value, list) or len(value) != count or any(type(x) is not int for x in value)):
            raise ValueError(f"{key} must be null or a list of {count} integers.")
    if normalized["resize"] is not None:
        if min(normalized["resize"]) <= 0:
            raise ValueError("Resize dimensions must be positive.")
        image = image.resize(tuple(normalized["resize"]), filters[normalized["resample"]])
    if normalized["crop"] is not None:
        left, top, width, height = normalized["crop"]
        if min(left, top) < 0 or min(width, height) <= 0 or left + width > image.width or top + height > image.height:
            raise ValueError("Reference crop is outside the image.")
        image = image.crop((left, top, left + width, top + height))
    return image, normalized


def read_split(path, dataset, *, evaluation_split=None, sparse_selection=DEFAULT_SPARSE_SELECTION,
               full_selection="all"):
    """Delegate dataset policy enforcement to its independent shared module."""
    split = load_frozen_split(path, dataset, SCENES[dataset], sparse_selection=sparse_selection,
                                           full_selection=full_selection)
    return (split if evaluation_split is None else
            bind_evaluation(split, dataset, evaluation_split, SCENES[dataset]))


def reference_image(dataset, image_id, transform):
    return prepare_rgb(dataset, SCENES[dataset], image_id, transform)


def import_reference_dataset(dataset, source_root):
    policy, rgb_dir = get_policy(dataset), SCENES[dataset]
    source_path = source_root / "configs" / "splits" / dataset / "split.json"
    if file_hash(source_path) != policy.source_sha256:
        raise ValueError(f"Reference snapshot changed: {source_path}")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source["scene"] != dataset or len(source["frames"]) != policy.frame_count:
        raise ValueError("Unexpected reference inventory.")
    expected_files = {f"{policy.image_id(rank)}.png" for rank in range(policy.frame_count)}
    if {path.name for path in rgb_dir.glob("*.png")} != expected_files:
        raise ValueError("Local original PNG inventory does not match the reference scene.")
    frames, imported = [], {name: [] for name in ("full_train_ids", "val_ids", "test_ids", "excluded_ids")}
    partition_names = {"train": "full_train_ids", "val": "val_ids", "test": "test_ids", "excluded": "excluded_ids"}
    for rank, item in enumerate(source["frames"]):
        image_id = policy.image_id(rank)
        if item["frame_id"] != rank or item["name"] != f"{image_id}.png":
            raise ValueError("Reference original ranks or filenames changed.")
        path = rgb_dir / item["name"]
        frame = {"original_index": rank, "image_id": image_id,
                 "image_sha256": file_hash(path), "image_pixel_sha256": pixel_hash(path)}
        # Waymo reference hashes describe a different undistortion/resize pipeline.
        # Match its original IDs/partitions, not its prepared image bytes.
        if dataset != "waymo-405841" and any(frame[key] != item[key] for key in ("image_sha256", "image_pixel_sha256")):
            raise ValueError(f"Local raw RGB differs from reference content: {dataset}/{image_id}")
        frames.append(frame)
        imported[partition_names[item["split"]]].append(image_id)
    if derive_content_partitions(frames) != imported:
        raise ValueError("Local RGB content does not reproduce the imported fixed-holdout exclusions.")
    train = set(imported["full_train_ids"])
    print(f"Selecting {policy.sparse_budget} views from {dataset}: {len(train)} Full training images.", flush=True)
    sparse, audit = select_sparse([frame for frame in frames if frame["image_id"] in train], policy.sparse_budget,
                                  lambda image_id: prepare_rgb(dataset, rgb_dir, image_id)[0])
    return {"scene": dataset, "selection_protocol_id": SELECTION_PROTOCOL_ID,
            "source_repository": "https://github.com/KTfine/ICV_P4",
            "source_split_path": f"configs/splits/{dataset}/split.json",
            "source_split_sha256": policy.source_sha256,
            "source_image_note": "Original-ID partition parity only; Waymo reference preprocessing is not adopted.",
            "sparse_budget_basis": {"original_frame_count": policy.frame_count, "assignment_stride": policy.sparse_stride,
                                    "rule": "ceil(original_frame_count / assignment_stride); custom membership, not uniform BRPO sampling"},
            **imported, "sparse_train_ids": sparse, "preview_image_id": policy.preview_image_id,
            "frames": frames, "sparse_selection": audit}
