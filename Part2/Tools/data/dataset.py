"""Shared executable split rules, RGB preprocessing and experiment-input validation."""
from pathlib import Path
import hashlib
from Part1.Tools.data.layout import rgb_directory
from Part1.Tools.data.protocol import selection, inventory, object_hash, COURSE_PROTOCOL, MIP_PROTOCOL

PART2 = Path(__file__).resolve().parents[2]
DATA = PART2.parent/'Data'
COURSE_SCENES = ('waymo-405841','dl3dv-2','re10k-1')
BONUS_SCENES = ('mip360-counter','mip360-garden')
SCENES = {scene:rgb_directory(scene) for scene in COURSE_SCENES + BONUS_SCENES}
GROUP_NAMES = ('full_train_ids','sparse_train_ids','val_ids','test_ids','excluded_ids')
EVALUATION_SPLITS = {'validation':'val_ids','test':'test_ids'}
DEFAULT_SPARSE_SELECTION = 'uniform'


def experiment_scenes(scope, evaluation_split='test'):
    scopes = {'course': COURSE_SCENES, 'bonus': BONUS_SCENES,
              'all': COURSE_SCENES + BONUS_SCENES}
    if scope not in scopes:
        raise ValueError('Choose datasets: course, bonus or all.')
    scenes = scopes[scope]
    if evaluation_split == 'validation' and scope != 'course':
        raise ValueError('Counter and Garden have no validation split; use --datasets course.')
    return scenes


def scene_rgb_dir(dataset):
    return rgb_directory(dataset)


def image_path(dataset,rgb_dir,image_id):
    return Path(rgb_dir)/(image_id+('.JPG' if dataset.startswith('mip360-') else '.png'))


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):value.update(block)
    return value.hexdigest()


def canonical_selection(dataset,protocol_id=None):
    split=selection(dataset)
    if protocol_id is not None and protocol_id!=split['selection_protocol_id']:
        raise ValueError('This run predates executable protocol records; import its report as historical evidence.')
    return split


def evaluation_selection(split,dataset,evaluation_split):
    from Part1.Tools.data.protocol import midpoint
    if evaluation_split not in EVALUATION_SPLITS:
        raise ValueError('Use validation or test.')
    ids=split[EVALUATION_SPLITS[evaluation_split]]
    if not ids or set(ids)&set(split['full_train_ids']):
        raise ValueError('Evaluation needs a nonempty disjoint held-out partition.')
    frames,_,_=inventory(dataset)
    return {'evaluation_split':evaluation_split,'eval_ids':list(ids),'preview_image_id':midpoint(frames,ids)}


def bind_evaluation(split,dataset,evaluation_split,rgb_dir):
    chosen=evaluation_selection(split,dataset,evaluation_split)
    return {**split,**chosen,'source_sha256':file_hash(image_path(dataset,rgb_dir,chosen['preview_image_id']))}


def read_split(dataset,*,evaluation_split=None,sparse_selection='uniform',full_selection='all'):
    if sparse_selection!='uniform' or full_selection!='all':
        raise ValueError('Only the documented final sampling rules are supported.')
    split=selection(dataset)
    return split if evaluation_split is None else bind_evaluation(split,dataset,evaluation_split,rgb_directory(dataset))


def reference_image(dataset,image_id,transform):
    return prepare_rgb(dataset,rgb_directory(dataset),image_id,transform)


def validate_recorded_selection(metadata,dataset,*,historical=False):
    expected=selection(dataset)
    chosen=evaluation_selection(expected,dataset,metadata['evaluation_split'])
    setting=metadata['setting']
    if setting not in ('full','sparse'):raise ValueError('Unknown reconstruction setting.')
    checks={**{k:expected[k] for k in GROUP_NAMES},**chosen,
            'input_ids':expected[f'{setting}_train_ids'],'dataset_sha256':expected['dataset_sha256']}
    if not historical:
        checks.update({k:expected[k] for k in ('partition_sha256','selection_protocol_id')})
    for key,value in checks.items():
        if metadata.get(key)!=value:raise ValueError(f'Experiment inputs differ from the executable rule: {dataset}/{key}')


def materialize_inputs(record, destination):
    """Write only approved training RGBs; never copy reference camera files."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for image_id in record["input_ids"]:
        image, _ = prepare_rgb(record["dataset"], Path(record["rgb_dir"]), image_id)
        image.save(destination / f"{image_id}.png")
    return destination


def raw_calibration(dataset, rgb_dir, image_id):
    """Return lens calibration only; reference extrinsics never enter RGB preprocessing."""
    import numpy as np
    from PIL import Image
    from Part1.Tools.data.references import read_cameras
    from Part1.Tools.data.layout import rgb_directory
    if Path(rgb_dir).resolve() != rgb_directory(dataset).resolve():
        raise ValueError('Calibration must correspond to the canonical Original images.')
    _, cameras = read_cameras(dataset)
    camera = cameras[image_id]
    with Image.open(image_path(dataset, rgb_dir, image_id)) as image:
        size = image.size
    if size != (camera['width'], camera['height']):
        raise ValueError('Original image dimensions differ from calibration.')
    return np.asarray(camera['K']), np.asarray(camera['distortion']), size


def default_transform(dataset, rgb_dir, image_id):
    from PIL import Image
    with Image.open(image_path(dataset, rgb_dir, image_id)) as image:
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
    with Image.open(image_path(dataset, rgb_dir, image_id)) as source:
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
