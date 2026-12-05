"""Numbered run storage, atomic writes and provenance-checked result loading."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import tempfile

from Part2.Tools.data import dataset as protocol
from Part2.Tools.data.dataset import PART2, SCENES, file_hash, object_hash, reference_image
from Part1.Tools.configs.paths import run_directory

SETTINGS = ("full", "sparse")

METRICS = (
    "num_input_views", "num_registered_views", "registration_rate",
    "psnr", "ssim", "lpips", "ate_rmse", "rotation_error_deg",
    "initialization_seconds", "total_seconds", "peak_vram_gb",
)
FIELDS = [
    "dataset", "evaluation_split", "num_input_views", "num_registered_views", "registration_rate",
    "num_eval_images", "psnr", "ssim", "lpips", "ate_rmse", "rotation_error_deg",
    "initialization_seconds", "total_seconds", "peak_vram_gb", "preview_image_id",
]
COMPARISON_FIELDS = ["dataset", "evaluation_split", "num_eval_images", "preview_image_id"] + [
    f"{prefix}_{metric}" for metric in METRICS for prefix in ("full", "sparse", "delta")
]
PNG_METADATA_KEY = "part2_experiment"


def metrics_hash(row):
    # CSV parsing may turn 20 into 20.0; bind equivalent numeric values equally.
    return object_hash({key: float(value) if isinstance(value, (int, float)) else value
                        for key, value in row.items()})


def write_json(path, value, *, replace=False):
    path = Path(path)
    if not replace:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".record-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_csv(path, fields, rows, *, replace=False):
    """Atomically update the current round, never append unrelated rounds."""
    path = Path(path)
    if not replace:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, prefix=".metrics-", delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def positive_integer(value):
    if not re.fullmatch(r"[1-9][0-9]*", str(value)):
        raise argparse.ArgumentTypeError("Round numbers must be positive integers without leading zeros.")
    return int(value)


def next_round(logs):
    numbers = [int(p.name) for p in logs.iterdir() if re.fullmatch(r"[1-9][0-9]*", p.name)] if logs.exists() else []
    return max(numbers, default=0) + 1


def validate_metrics(metrics, input_count):
    if not isinstance(metrics, dict) or set(metrics) - set(METRICS):
        raise ValueError("The backend must return a dictionary containing only known metric names.")
    if type(input_count) is not int or input_count <= 0:
        raise ValueError("num_input_views must be a positive integer.")
    registered = metrics.get("num_registered_views")
    if type(registered) is not int or not 0 < registered <= input_count:
        raise ValueError("num_registered_views must be positive and no greater than num_input_views.")
    result = {name: metrics.get(name) for name in METRICS}
    result.update(num_input_views=input_count, registration_rate=registered / input_count)
    for name, value in result.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite or null.")
        if name not in {"psnr", "ssim"} and value < 0:
            raise ValueError(f"{name} cannot be negative.")
    if result["ssim"] is not None and not -1 <= result["ssim"] <= 1:
        raise ValueError("SSIM must be in [-1, 1].")
    if result["rotation_error_deg"] is not None and result["rotation_error_deg"] > 180:
        raise ValueError("Mean rotation error cannot exceed 180 degrees.")
    initial, total = result["initialization_seconds"], result["total_seconds"]
    if initial is not None and total is not None and initial > total:
        raise ValueError("Total reconstruction time must include initialization time.")
    return result


def pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin
    except ImportError as error:
        raise ValueError("Pillow is required for image storage. Run bash Scripts/install.sh part2.") from error
    return Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin


def preview_filename(dataset, image_id, setting):
    return f"{dataset}__{image_id}__{setting}.png"


def render_path(dataset, image_id, setting, parameters):
    preset = parameters['experiment']['preset']
    if preset not in ('baseline', 'tuned'):
        preset = 'inherited'
    split = parameters['experiment']['evaluation_split']
    suffix = '' if split == 'test' else '__validation'
    return PART2/'Output/Images'/dataset/f'{preset}__{setting}{suffix}__{image_id}.png'


def save_scene_result(result, record, round_dir, parameters):
    """Validate a real backend result and save one preview plus its CSV row."""
    if not isinstance(result, dict):
        raise ValueError("The backend result must be a dictionary.")
    dataset, setting = record["dataset"], record["setting"]
    protocol.validate_recorded_selection(record, dataset)
    evaluated = result.get("evaluated_ids")
    if (result.get("evaluation_split") != record["evaluation_split"]
            or not isinstance(evaluated, list) or evaluated != record["eval_ids"]):
        raise ValueError("The backend must evaluate exactly the selected held-out partition in its frozen order.")
    metrics = validate_metrics(result.get("metrics"), len(record["input_ids"]))
    image_id = record["preview_image_id"]
    row = {"dataset": dataset, "evaluation_split": record["evaluation_split"], **metrics,
           "num_eval_images": len(evaluated), "preview_image_id": image_id}
    reference, transform = reference_image(dataset, image_id, result.get("reference_transform", {}))
    if file_hash(protocol.image_path(dataset, SCENES[dataset], image_id)) != record["source_sha256"]:
        raise ValueError("The reference image changed during reconstruction.")
    Image, _, _, _, PngImagePlugin = pillow()
    preview_path = result.get("preview_path")
    if not isinstance(preview_path, (str, Path)):
        raise ValueError("The backend must return preview_path pointing to a rendered PNG.")
    with Image.open(preview_path) as source:
        if source.format != "PNG" or source.mode != "RGB" or source.size != reference.size:
            raise ValueError("The rendered preview must be an RGB PNG matching the processed reference size.")
        rendered = source.copy()
    provenance = {key: record[key] for key in (
        "model", "dataset", "setting", "round", "input_ids", "evaluation_split", "eval_ids", "preview_image_id",
        "split_sha256", "dataset_sha256", "source_sha256", "evaluation_id",
        "selection_protocol_id", "partition_sha256",
        "reference_sha256", "implementation_sha256",
    )}
    provenance.update(reference_transform=transform, parameters_sha256=object_hash(parameters),
                      metrics_sha256=metrics_hash(row))
    provenance.update({key:record[key] for key in protocol.GROUP_NAMES})
    if "reevaluation" in record:
        provenance["reevaluation"] = record["reevaluation"]
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text(PNG_METADATA_KEY, json.dumps(provenance, sort_keys=True))
    destination = Path(round_dir) / preview_filename(dataset, image_id, setting)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        rendered.save(stream, format="PNG", pnginfo=metadata)
    return row


def load_run(model_dir, setting, number):
    """Load a complete round and bind CSV rows to their preview provenance."""
    directory = run_directory('Part2', number) / setting
    parameter_file = directory / "parameters.json"
    if not parameter_file.exists():
        parameter_file = directory.parent / "parameters.json"
    parameters = json.loads(parameter_file.read_text(encoding="utf-8"))
    if 'data_protocol' not in parameters:
        raise ValueError('Legacy execution metadata is archival; use the public Result CSVs for reporting or create a new run.')
    if not isinstance(parameters, dict) or not {"seed", "model_parameters"} <= set(parameters):
        raise ValueError("parameters.json must contain seed and model_parameters.")
    if type(parameters["seed"]) is not int or parameters["seed"] < 0 or not isinstance(parameters["model_parameters"], dict):
        raise ValueError("Invalid recorded parameters.")
    with (directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected metrics.csv columns: {directory}")
        raw_rows = list(reader)
    expected_scenes = list(parameters['data_protocol']['datasets'])
    if [row['dataset'] for row in raw_rows] != expected_scenes:
        raise ValueError('Each round must contain every dataset declared in its plan.')
    phases = {row.get("evaluation_split") for row in raw_rows}
    if len(phases) != 1 or not phases <= protocol.EVALUATION_SPLITS.keys():
        raise ValueError("All three datasets in a round must use the same evaluation split: validation or test.")
    Image, *_ = pillow()
    rows, images, provenance = {}, {}, {}
    model_name = "i3dgs"
    for raw in raw_rows:
        if None in raw or any(value is None for value in raw.values()):
            raise ValueError("Malformed CSV row.")
        dataset = raw["dataset"]
        values = {key: float(raw[key]) if raw[key] else None for key in METRICS}
        for key in ("num_input_views", "num_registered_views"):
            value = values[key]
            if value is None or not math.isfinite(value) or not value.is_integer():
                raise ValueError(f"Incomplete or invalid round: {dataset}/{key}")
            values[key] = int(value)
        metrics = validate_metrics(values, values["num_input_views"])
        if values["registration_rate"] is None or not math.isclose(values["registration_rate"], metrics["registration_rate"], rel_tol=1e-9):
            raise ValueError("Recorded registration_rate is inconsistent with view counts.")
        eval_count = positive_integer(raw["num_eval_images"])
        image_id = raw["preview_image_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", image_id):
            raise ValueError("Invalid preview image ID.")
        row = {"dataset": dataset, "evaluation_split": raw["evaluation_split"], **metrics,
               "num_eval_images": eval_count, "preview_image_id": image_id}
        path = directory / preview_filename(dataset,image_id,setting)
        with Image.open(path) as source:
            if source.format != "PNG" or source.mode != "RGB":
                raise ValueError("Stored previews must be RGB PNG images.")
            meta = json.loads(source.info.get(PNG_METADATA_KEY, "null"))
            images[dataset] = source.copy()
        if not isinstance(meta, dict):
            raise ValueError("Missing preview provenance; this round cannot be safely compared.")
        selection_meta = dict(meta)
        if not all(key in selection_meta for key in protocol.GROUP_NAMES):
            # Older previews bind the partition hash without repeating every ID.
            # Expand only when that cryptographic partition identity still agrees.
            frozen = protocol.canonical_selection(dataset, meta.get('selection_protocol_id'))
            if meta.get('partition_sha256') != frozen['partition_sha256']:
                raise ValueError('The preview partition identity changed.')
            selection_meta.update({key:frozen[key] for key in protocol.GROUP_NAMES})
        protocol.validate_recorded_selection(selection_meta, dataset)
        expected = {"model": model_name, "dataset": dataset, "setting": setting, "round": number,
                    "evaluation_split": raw["evaluation_split"],
                    "preview_image_id": image_id, "parameters_sha256": object_hash(parameters),
                    "metrics_sha256": metrics_hash(row)}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"Preview provenance mismatch: {dataset}/{key}")
        eval_ids, input_ids = meta.get("eval_ids"), meta.get("input_ids")
        if (not isinstance(eval_ids, list) or not isinstance(input_ids, list)
                or any(not isinstance(i, str) for i in eval_ids + input_ids)
                or len(eval_ids) != eval_count or len(set(eval_ids)) != eval_count
                or image_id not in eval_ids or len(input_ids) != metrics["num_input_views"]
                or len(set(input_ids)) != len(input_ids) or set(input_ids) & set(eval_ids)):
            raise ValueError("The recorded evaluation support is incomplete or inconsistent.")
        reference, transform = reference_image(dataset, image_id, meta.get("reference_transform"))
        if file_hash(protocol.image_path(dataset, SCENES[dataset], image_id)) != meta.get("source_sha256"):
            raise ValueError("The original preview image changed since this experiment.")
        if images[dataset].size != reference.size or transform != meta["reference_transform"]:
            raise ValueError("Preview resolution or preprocessing mismatch.")
        rows[dataset], provenance[dataset] = row, meta
    expected_names = {'metrics.csv'} | {
        preview_filename(dataset, row['preview_image_id'], setting) for dataset, row in rows.items()
    }
    allowed = {'parameters.json', 'per_image_metrics.csv', 'renders'}
    names = {p.name for p in directory.iterdir()}
    if not expected_names <= names or names - expected_names - allowed:
        raise ValueError(f'Unexpected or missing run files: {directory}')
    return rows, images, provenance, parameters


def next_experiment(artifact_root):
    """Never reuse a historical public or external-cache experiment ID."""
    return max(next_round(run_directory('Part2', '1').parent),
               next_round(Path(artifact_root) / "i3dgs"))


def append_log(root, message):
    from datetime import datetime, timezone
    with (Path(root) / "run.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
    print(message, flush=True)


def save_run_tables(root, jobs, scenes):
    """Atomically publish per-scene aggregates and all held-out image scores."""
    for setting in SETTINGS:
        records = [jobs.get(f"{setting}/{scene}") for scene in scenes]
        rows, per_image = [], []
        for scene, item in zip(scenes, records):
            row = dict.fromkeys(FIELDS)
            row["dataset"] = scene
            if item is not None and item.get("row") is not None:
                row = item["row"]
                audit = json.loads(Path(item["evaluation_file"]).read_text())
                per_image.extend({"dataset": scene, "evaluation_split": row["evaluation_split"], **frame}
                                 for frame in audit["per_frame_scores"])
            rows.append(row)
        directory = Path(root) / setting
        directory.mkdir(exist_ok=True)
        write_csv(directory / "metrics.csv", FIELDS, rows, replace=True)
        if per_image:
            write_csv(directory / "per_image_metrics.csv",
                      ["dataset", "evaluation_split", "image_id", "psnr", "ssim", "lpips"],
                      per_image, replace=True)


def publish_scene(result, record, root, parameters, *, diagnostics=True):
    """Save a completed scene and return a resumable, hash-bound job record."""
    import shutil
    directory = Path(root) / record["setting"]
    directory.mkdir(parents=True, exist_ok=True)
    preview = directory / preview_filename(record['dataset'], record['preview_image_id'], record['setting'])
    # A crash may have occurred between publishing a preview and its job record.
    # A retry preserves that file and accepts it only if its provenance matches.
    if preview.exists():
        expected = {"round": record["round"], "setting": record["setting"], "dataset": record["dataset"],
                    "parameters_sha256": object_hash(parameters),
                    "implementation_sha256": record["implementation_sha256"]}
        Image, *_ = pillow()
        with Image.open(preview) as image:
            meta = json.loads(image.info.get(PNG_METADATA_KEY, "null"))
            pixels = image.copy()
        if not isinstance(meta, dict) or any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing preview does not belong to this frozen run.")
        with Image.open(result["preview_path"]) as cached:
            if pixels.size != cached.size or pixels.tobytes() != cached.convert("RGB").tobytes():
                raise ValueError("Existing preview pixels differ from the completed worker.")
        row = {"dataset": record["dataset"], "evaluation_split": record["evaluation_split"],
               **validate_metrics(result["metrics"], len(record["input_ids"])),
               "num_eval_images": len(record["eval_ids"]), "preview_image_id": record["preview_image_id"]}
        if meta["metrics_sha256"] != metrics_hash(row):
            raise ValueError("Existing preview metrics differ from the completed worker.")
    else:
        row = save_scene_result(result, record, directory, parameters)
    workspace = Path(record["artifact_dir"])
    audit = json.loads((workspace / "evaluation.json").read_text())
    files = {path.name: file_hash(path) for path in (workspace / "result.json", workspace / "evaluation.json")}
    item = {"row": row, "workspace": str(workspace), "evaluation_file": str(workspace / "evaluation.json"),
            "artifact_sha256": files, "request_sha256": object_hash(record)}
    if diagnostics:
        item["reconstruction"] = audit.get("reconstruction_diagnostics", {})
    return item


def save_comparison(number):
    from Part2.Tools.metrics.evaluation import compare_round
    rows, _, _ = compare_round(PART2, number)
    write_csv(run_directory('Part2', number) / "comparison.csv", COMPARISON_FIELDS, rows, replace=True)
    return rows
