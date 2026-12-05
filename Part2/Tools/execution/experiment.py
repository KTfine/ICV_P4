"""Plan and execute matched Full/Sparse experiments across all course scenes."""
from pathlib import Path
import copy
import json
import os
import signal
import subprocess
import sys
import time
from Part1.Tools.data.layout import reference_path
from Part1.Tools.configs.paths import part2_directory, environment_sources, run_directory
from Part2.Tools.data.dataset import PART2, file_hash, object_hash
from Part2.Tools.execution.runtime import CACHE, verify_source, configure_environment

def implementation_hash(model_dir=PART2 / "Tools"):
    """Hash execution code, excluding only the separately frozen entry settings."""
    import ast
    root = Path(model_dir)
    records = {}
    paths = [*root.rglob('*.py'), PART2/'run_experiment.py', PART2.parent/'Part1/Tools/configs/paths.py', PART2.parent/'Part1/Tools/execution/gpu_guard.py',
             PART2.parent/'Part1/Tools/records/storage.py',
             * (PART2.parent/'Part1/Tools/data').glob('*.py'),
             * (PART2.parent/'Data').glob('*/reference_*.json')]
    paths.extend(environment_sources())
    for path in sorted(paths):
        name = str(path.relative_to(PART2.parent))
        if path.name == 'run_experiment.py':
            tree = ast.parse(path.read_text())
            tree.body = [node for node in tree.body if not (
                isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == 'EXPERIMENT' for target in node.targets))]
            records[name] = object_hash(ast.dump(tree, include_attributes=False))
        else:
            records[name] = file_hash(path)
    return object_hash(records)


def run_worker(record, request, timeout):
    """One fresh GPU process per scene; terminate only its own process group."""
    from Part2.Tools.records.storage import write_json
    request = Path(request)
    if request.exists():
        if json.loads(request.read_text()) != record:
            raise ValueError("An existing worker request differs from the frozen run.")
    else:
        write_json(request, record)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(record["gpu"]),
                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(record["seed"]),
                   "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "OPENBLAS_NUM_THREADS": "4", "WANDB_MODE": "disabled"}
    with request.with_suffix(".log").open("a", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, "-B", "-m", "Part1.Tools.execution.gpu_guard", "--gpu", str(record["gpu"]), "--",
                                    sys.executable, "-B", "-m", "Part2.Tools.models.i3dgs", "--job", str(request)],
                                   env=environment, cwd=PART2.parent, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            process.wait(timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"Worker failed with code {process.returncode}; see {request.with_suffix('.log')}")
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    return json.loads((Path(record["artifact_dir"]) / "result.json").read_text())


def plan_experiment(experiment, args):
    """Read-only six-job planning, including checkpoint provenance when requested."""
    from Part2.Tools.configs.settings import (
        experiment_parameters,
        resolve_configuration,
        PRESET_VERSION,
        UPSTREAM_COMMIT,
    )
    from Part2.Tools.data.dataset import SCENES, read_split, experiment_scenes
    from Part2.Tools.data.cameras import load_references
    from Part2.Tools.metrics.evaluation import EVALUATION_ID
    from Part2.Tools.records import storage
    artifact_root = args.artifact_root.resolve()
    if artifact_root.is_relative_to(PART2):
        raise ValueError("Heavyweight artifacts must remain outside Part2.")
    upstream = verify_source(args.upstream_dir.resolve(), UPSTREAM_COMMIT)
    settings = experiment["execution"]
    source_run = settings["source_run"]
    number = source_run if settings["resume"] else args.round or storage.next_experiment(artifact_root)
    if settings["resume"] and args.round not in (None, number):
        raise ValueError("A resume must use the source run ID.")
    root = run_directory('Part2', number)
    artifact_dir = artifact_root / "i3dgs" / str(number)
    if not settings["resume"] and (root.exists() or artifact_dir.exists()):
        raise FileExistsError(f"Run {number} already exists. Nothing was overwritten.")
    selected_scenes = experiment_scenes(experiment['datasets'], experiment['evaluation_split'])
    splits = {scene: read_split(scene,
                               evaluation_split=experiment["evaluation_split"],
                               sparse_selection="uniform", full_selection="all") for scene in selected_scenes}
    configuration = (resolve_configuration(upstream, experiment_parameters(experiment))
                     if settings["mode"] == "train_evaluate" else None)
    code_hash = implementation_hash()
    source_snapshot = None
    sources = {}
    if settings["mode"] == "evaluate_only":
        for setting in storage.SETTINGS:
            rows, _, meta, snapshot = storage.load_run(PART2, setting, source_run)
            if source_snapshot is not None and source_snapshot != snapshot:
                raise ValueError("Source Full/Sparse model parameters differ.")
            source_snapshot = snapshot
            for scene, split in splits.items():
                request_path = artifact_root / "i3dgs" / str(source_run) / f"{setting}__{scene}.json"
                record = json.loads(request_path.read_text())
                if record.get("reevaluation") or record.get("checkpoint_source"):
                    raise ValueError("Select an original training run, not a chained re-evaluation.")
                if (record["input_ids"] != split[f"{setting}_train_ids"]
                        or record["parameters"] != snapshot["model_parameters"]
                        or record["seed"] != snapshot["seed"]
                        or record["implementation_sha256"] != meta[scene]["implementation_sha256"]):
                    raise ValueError("Source request differs from the published training configuration.")
                for key in ("dataset_sha256", "partition_sha256", "selection_protocol_id"):
                    if record[key] != split[key]:
                        raise ValueError(f"Source training protocol differs: {scene}/{key}")
                work = Path(record["artifact_dir"])
                audit_path, result_path = work / "evaluation.json", work / "result.json"
                audit, result = json.loads(audit_path.read_text()), json.loads(result_path.read_text())
                metrics = storage.validate_metrics(result["metrics"], len(record["input_ids"]))
                if any(rows[scene][key] != metrics[key] for key in storage.METRICS):
                    raise ValueError("Cached source scores differ from published metrics.")
                checkpoint = part2_directory(snapshot['experiment']['preset'], setting, scene)
                receipt = json.loads((checkpoint / 'training.json').read_text())
                if str(receipt['source_run']) != str(source_run):
                    raise ValueError('The retained scene was replaced by a different training run.')
                if any(file_hash(checkpoint / name) != value for name, value in receipt['checkpoint_sha256'].items()):
                    raise ValueError('The retained scene differs from its training metadata.')
                files = [request_path, audit_path, result_path, checkpoint / "hierarchy.ply",
                         checkpoint / "metadata.json", reference_path(scene)]
                sources[(setting, scene)] = {"checkpoint": str(checkpoint), "evaluation": str(audit_path),
                    "result": str(result_path), "sha256": {str(path): file_hash(path) for path in files},
                    "source_round": source_run, "original_implementation_sha256": record["implementation_sha256"]}
        configuration = copy.deepcopy(source_snapshot["model_parameters"])
    frozen_experiment = copy.deepcopy(experiment)
    # Resume/plot switches are execution instructions, not scientific identity.
    frozen_experiment.pop("plotting")
    frozen_experiment["execution"].update(resume=False, dry_run=False)
    if settings["resume"]:
        frozen_experiment["execution"]["source_run"] = None
    snapshot = {"seed": experiment["seed"], "model_parameters": configuration,
                "experiment": frozen_experiment, "preset_version": PRESET_VERSION,
                "implementation_sha256": code_hash, "layout_version": "single-i3dgs-v1"}
    if source_snapshot:
        snapshot["parameter_source"] = {"run": source_run, "parameters_sha256": object_hash(source_snapshot)}
        snapshot["experiment"]["preset"] = source_snapshot['experiment']['preset']
    jobs = []
    for setting in storage.SETTINGS:
        for scene, split in splits.items():
            reference_file = (args.reference_dir / f"{scene}.json").resolve() if args.reference_dir is not None else reference_path(scene)
            load_references(reference_file, scene, split["full_train_ids"] + split["eval_ids"], split=split)
            record = {**split, "model": "i3dgs", "dataset": scene, "setting": setting, "round": number,
                "seed": experiment["seed"], "parameters": configuration,
                "input_ids": split[f"{setting}_train_ids"], "rgb_dir": str(SCENES[scene]),
                "evaluation_id": EVALUATION_ID, "reference_file": str(reference_file),
                "reference_sha256": file_hash(reference_file), "implementation_sha256": code_hash,
                "adapter_sha256": file_hash(PART2 / "Tools/models/i3dgs.py"), "upstream_dir": str(upstream),
                "artifact_dir": str(artifact_dir / setting / scene), "gpu": experiment["gpu"],
                "checkpoint_dir": str(artifact_dir / setting / scene / 'model'),
                "preset": snapshot['experiment']['preset'],
                "save_all_renders": experiment["saving"]["all_rendered_images"]}
            if sources:
                record["execution_kind"] = "checkpoint_reevaluation"
                record["checkpoint_source"] = sources[(setting, scene)]
                record["reevaluation"] = {"execution_kind": "checkpoint_reevaluation",
                    "source_round": source_run, "checkpoint_reused_without_training": True,
                    "reconstruction_cost_fields": "Inherited from the source training run."}
            jobs.append(record)
    snapshot["data_protocol"] = {
        "evaluation_id": EVALUATION_ID, "sparse_selection": "uniform", "full_selection": "all",
        "datasets": {scene: {
            **{key: split[key] for key in ("full_train_ids", "sparse_train_ids", "eval_ids",
                                           "preview_image_id", "split_sha256", "dataset_sha256",
                                           "partition_sha256", "selection_protocol_id")},
            "reference_sha256": next(record["reference_sha256"] for record in jobs if record["dataset"] == scene),
        } for scene, split in splits.items()},
    }
    if settings["resume"]:
        if not root.is_dir() or not artifact_dir.is_dir():
            raise ValueError("The source run is missing; resume cannot create a new run.")
        saved = json.loads((root / "parameters.json").read_text())
        if saved != snapshot:
            raise ValueError("Resume parameters/code differ from the frozen run.")
        identity = json.loads((root / "diagnostics.json").read_text())
        if identity["plan_sha256"] != object_hash(jobs):
            raise ValueError("Resume data, reference cameras, device or paths differ from the frozen run.")
    summary = {"run": number, "mode": settings["mode"], "preset": snapshot["experiment"]["preset"],
               "evaluation_split": experiment["evaluation_split"], "seed": experiment["seed"],
               "training": settings["mode"] == "train_evaluate", "experiments_started": False,
               "gpu_runtime_tested": False, "writes": False,
               "datasets": {scene: {"full": len(s["full_train_ids"]), "sparse": len(s["sparse_train_ids"]),
                           "validation": len(s["val_ids"]), "test": len(s["test_ids"]),
                           "evaluated": len(s["eval_ids"])} for scene, s in splits.items()},
               "jobs": len(jobs), "effective_configuration": configuration,
               "output": str(root), "artifacts": str(artifact_dir)}
    return {"number": number, "root": root, "artifacts": artifact_dir, "jobs": jobs,
            "parameters": snapshot, "experiment": experiment, "summary": summary}


def execute_experiment(plan, timeout):
    """Execute every scene/setting, resuming only hash-identical completed jobs."""
    import fcntl
    import shutil
    from Part2.Tools.records import storage
    from Part2.Tools.models import i3dgs as models
    from Part2.Tools.data.dataset import read_split
    from Part2.Evaluation.generate import plot_run
    root, artifacts, jobs = plan["root"], plan["artifacts"], plan["jobs"]
    experiment, snapshot = plan["experiment"], plan["parameters"]
    # This check occurs before any numbered public output is created.
    configure_environment()
    locks = CACHE / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / "i3dgs-experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if experiment["execution"]["resume"]:
            state = json.loads((root / "diagnostics.json").read_text())
        else:
            if root.exists() or artifacts.exists():
                raise FileExistsError("Run ID was reserved by another process.")
            artifacts.mkdir(parents=True, exist_ok=False)
            root.mkdir(parents=True, exist_ok=False)
            for setting in storage.SETTINGS:
                (root / setting).mkdir()
            storage.write_json(root / "parameters.json", snapshot)
            state = {"complete": False, "plan_sha256": object_hash(jobs), "jobs": {}, "failures": {}}
            storage.write_json(root / "diagnostics.json", state)
        for record in jobs:
            scene, setting = record["dataset"], record["setting"]
            key = f"{setting}/{scene}"
            try:
                if implementation_hash() != snapshot["implementation_sha256"]:
                    raise RuntimeError("Execution code changed after the run was frozen.")
                current = read_split(scene,
                                     evaluation_split=experiment["evaluation_split"])
                if any(record.get(name) != value for name, value in current.items()):
                    raise RuntimeError("Frozen dataset contents changed.")
                if file_hash(Path(record["reference_file"])) != record["reference_sha256"]:
                    raise RuntimeError("Reference cameras changed.")
                workspace = Path(record["artifact_dir"])
                if key in state["jobs"]:
                    item = state["jobs"][key]
                    if item["request_sha256"] != object_hash(record) or any(
                        file_hash(workspace / name) != digest for name, digest in item["artifact_sha256"].items()):
                        raise ValueError("A completed job changed; it cannot be reused.")
                    storage.append_log(root, f"Reusing completed job {key}.")
                    continue
                storage.append_log(root, f"Starting run {plan['number']}: {key}.")
                request = artifacts / f"{setting}__{scene}.json"
                if (workspace / "result.json").exists():
                    if not request.exists() or json.loads(request.read_text()) != record:
                        raise ValueError("Completed cached worker has no matching request.")
                    result = json.loads((workspace / "result.json").read_text())
                else:
                    if workspace.exists():
                        failed = artifacts / "failed_attempts"
                        failed.mkdir(exist_ok=True)
                        target = failed / f"{setting}__{scene}__{time.time_ns()}"
                        workspace.rename(target)
                        storage.append_log(root, f"Preserved failed worker files at {target}.")
                    result = run_worker(record, request, timeout)
                state["jobs"][key] = storage.publish_scene(result, record, root, snapshot,
                                                           diagnostics=experiment["saving"]["diagnostics"])
                state["failures"].pop(key, None)
            except KeyboardInterrupt:
                storage.append_log(root, "Interrupted; the run remains incomplete and resumable.")
                return 130
            except Exception as error:
                state["failures"][key] = f"{type(error).__name__}: {error}"
                storage.append_log(root, f"Failed {key}: {state['failures'][key]}")
            finally:
                storage.save_run_tables(root, state["jobs"], list(snapshot['data_protocol']['datasets']))
                storage.write_json(root / "diagnostics.json", state, replace=True)
        if state["failures"] or len(state["jobs"]) != len(jobs):
            storage.append_log(root, "Incomplete run: no paired comparison was published.")
            return 1
        if implementation_hash() != snapshot["implementation_sha256"]:
            raise RuntimeError("Execution code changed before final comparison.")
        if experiment['saving']['checkpoints'] and experiment['execution']['mode'] == 'train_evaluate':
            from Part2.Tools.records.checkpoints import retain
            for record in jobs:
                retain(record)
        storage.save_comparison(plan["number"])
        state["complete"] = True
        storage.write_json(root / "diagnostics.json", state, replace=True)
        from Part2.Tools.records.reporting import collect
        collect(plan['number'], experiment['plotting'].get('compare_with_run'))
        plot_run(plan["number"], experiment["plotting"])
        if not experiment["saving"]["checkpoints"] and experiment["execution"]["mode"] == "train_evaluate":
            # Delete only model directories owned by this successfully finished run.
            for record in jobs:
                target = Path(record['checkpoint_dir'])
                if target.is_symlink() or not target.resolve().is_relative_to(Path(record['artifact_dir']).resolve()):
                    raise ValueError("Refusing to remove a checkpoint outside this run.")
                if target.is_dir():
                    shutil.rmtree(target)
            storage.append_log(root, "Removed this run's model checkpoints as requested; metrics and renders remain.")
        storage.append_log(root, f"Completed run {plan['number']}: {len(jobs)//2} datasets, Full and Sparse.")
        return 0
