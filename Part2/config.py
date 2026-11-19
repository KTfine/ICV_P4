"""Versioned baseline/tuned presets and explicit configuration resolution."""
from __future__ import annotations

import copy
import importlib.metadata
import math
import sys

from runtime import load_module, WEIGHTS, DA3_COMMIT, MEGALOC_COMMIT, MONO_SHA256
from methods.bootstrap import STRATEGIES
from methods.window_selection import STRATEGIES as WINDOW_STRATEGIES, VERSION as WINDOW_VERSION, load_plan, resolve_scoring
from methods.geometry_selection import STRATEGY as GEOMETRY_STRATEGY, DEFAULTS as GEOMETRY_DEFAULTS, resolve_geometry
from methods.keyframes import MODES, VERSION, STRATEGIES as SUPPLEMENT_STRATEGIES

UPSTREAM_COMMIT = "cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42"
PRESET_VERSION = "official-and-validation-tuned-v1"

DEFAULT_PARAMETERS = {
    "num_kpts": 4096,
    "num_prev_keyframes_check": 20,
    "num_keyframes_miniba_bootstrap": 8,
    "num_pts_miniba_bootstrap": 4000,
    "iters_miniba_bootstrap": 150,
    "min_init_matches_count": 200,
    "min_bootstrap_matches_count": 400,
    "min_num_inliers": 50,
    "num_prev_keyframes_miniba_incr": 5,
    "baseline_thresh": 100.0,
    "min_3d_points": 500,
    "num_pts_miniba_incr": 2000,
    "iters_miniba_incr": 40,
    "num_keyframes_localba": 20,
    "iters_localba": 10,
    "num_global_ba_rounds": 0,
    "num_iterations": 100,
    "finetune_epochs": 40,
    "min_displacement_floor_px": 20.0,
    "lr_poses": 0.00001,
    "lr_colour_corr": 0.0,
    "depth_conf_threshold": 0.25,
    "depth_grid_size": 2,
    "localba_fixed_ratio": 0.3,
    "init_proba_scaler": 2.0,
    "bootstrap_strategy": "native",
    "bootstrap_pool_size": 30,
    "bootstrap_pool_step": 10,
    "bootstrap_diversity_weight": 0.25,
    "bootstrap_plan_file": "",
    "bootstrap_window_scoring": {
        "mode": "legacy", "quality_weight": 0.1,
        "anchor_weight": 0.0, "inlier_saturation": 800,
    },
    "bootstrap_geometry": copy.deepcopy(GEOMETRY_DEFAULTS),
    "observation_replay": False,
    "observation_schedule": "replace_steps",
    "observation_fraction": 0.25,
    "observation_min_inliers": 100,
    "observation_min_inlier_ratio": 0.5,
    "observation_min_coverage": 0.25,
    "observation_min_support_views": 2,
    "observation_min_support_inliers": 30,
    "observation_median_error_ratio": 0.5,
    "supplement_mode": "off",
    "supplement_fraction": 0.25,
    "supplement_source_round": 0,
    "supplement_strategy": "chronological",
    "supplement_translation_fraction": 0.02,
    "supplement_rotation_degrees": 2.0,
    "supplement_inlier_saturation": 500,
}


# These are the exact original-parameter overrides used by historical round 100.
# Both presets retain the same RGB-only adapter and numerical compatibility fixes.
BASELINE_OVERRIDES = {
    "num_pts_miniba_bootstrap": 2000,
    "iters_miniba_bootstrap": 75,
    "num_iterations": 30,
    "lr_colour_corr": 0.001,
    "depth_grid_size": 4,
    "finetune_epochs": 0,
    "min_displacement_floor_px": 25.0,
}


def preset_parameters(name):
    if name not in ("baseline", "tuned"):
        raise ValueError("preset must be baseline or tuned.")
    return merge_parameters(DEFAULT_PARAMETERS, BASELINE_OVERRIDES if name == "baseline" else {})


def experiment_parameters(experiment):
    """Resolve independent parameter and method choices without mutating a preset."""
    parameters = preset_parameters(experiment["preset"])
    overrides = experiment["parameter_overrides"]
    if not isinstance(overrides, dict) or any(not isinstance(key, str) for key in overrides):
        raise ValueError("parameter_overrides must be a dictionary with string keys.")
    if any(key.startswith(("bootstrap_", "observation_", "supplement_")) for key in overrides):
        raise ValueError("Set method options in their named sections, not parameter_overrides.")
    parameters = merge_parameters(parameters, overrides)
    for section, prefix, extra in (
        ("initialization", "bootstrap_", set()),
        ("keyframe_supplement", "supplement_", {"enabled"}),
        ("nonkeyframe_replay", "observation_", {"enabled", "sampling"}),
    ):
        choices = experiment[section]
        if not isinstance(choices, dict):
            raise ValueError(f"{section} must be a dictionary.")
        updates = {prefix + key: value for key, value in choices.items() if key not in extra}
        if section != "initialization" and choices.get("enabled") is False:
            # Validate inactive values, but keep the exact frozen native preset.
            merge_parameters(parameters, updates)
            continue
        parameters = merge_parameters(parameters, updates)
    for section in ("keyframe_supplement", "nonkeyframe_replay"):
        if type(experiment[section]["enabled"]) is not bool:
            raise ValueError(f"{section}.enabled must be a boolean.")
    replay = experiment["nonkeyframe_replay"]
    if replay["sampling"] != "with_replacement":
        raise ValueError("Only the implemented with-replacement replay sampler is supported.")
    parameters["observation_replay"] = replay["enabled"]
    supplement = experiment["keyframe_supplement"]
    if not supplement["enabled"]:
        parameters["supplement_mode"] = "off"
        if parameters["supplement_source_round"]:
            raise ValueError("A disabled supplement cannot specify a control source round.")
    elif parameters["supplement_mode"] == "off":
        raise ValueError("An enabled supplement needs geometry or keyframe_control mode.")
    if (replay["enabled"] or supplement["enabled"]) and parameters["finetune_epochs"] <= 0:
        raise ValueError("Replay/supplement experiments require positive finetune_epochs.")
    return parameters


def validate_experiment(value):
    """Reject silent typos, invalid execution modes and incompatible switches."""
    expected = {"preset", "parameter_overrides", "seed", "evaluation_split", "gpu",
                "initialization", "keyframe_supplement", "nonkeyframe_replay",
                "execution", "saving", "plotting"}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"Experiment fields must be exactly {sorted(expected)}.")
    if type(value["seed"]) is not int or value["seed"] != 42:
        raise ValueError("The frozen experiment protocol requires seed 42.")
    if type(value["gpu"]) is not int or value["gpu"] < 0:
        raise ValueError("gpu must be a nonnegative integer.")
    if value["evaluation_split"] not in ("validation", "test"):
        raise ValueError("evaluation_split must be validation or test.")
    sections = {
        "execution": {"mode", "source_run", "resume", "dry_run"},
        "saving": {"checkpoints", "all_rendered_images", "diagnostics"},
        "plotting": {"enabled", "image_comparison", "metric_comparison", "compare_with_run"},
    }
    for section, fields in sections.items():
        if not isinstance(value[section], dict) or set(value[section]) != fields:
            raise ValueError(f"Unexpected {section} fields.")
    execution = value["execution"]
    if execution["mode"] not in ("train_evaluate", "evaluate_only", "plot_only"):
        raise ValueError("Unknown execution mode.")
    for section, fields in {
        "execution": ("resume", "dry_run"),
        "saving": ("checkpoints", "all_rendered_images", "diagnostics"),
        "plotting": ("enabled", "image_comparison", "metric_comparison"),
    }.items():
        if any(type(value[section][key]) is not bool for key in fields):
            raise ValueError(f"{section} switches must be booleans.")
    for item in (execution["source_run"], value["plotting"]["compare_with_run"]):
        if item is not None and (type(item) is not int or item <= 0):
            raise ValueError("Source/comparison run IDs must be positive integers or None.")
    if (execution["mode"] != "train_evaluate" or execution["resume"]) and execution["source_run"] is None:
        raise ValueError("This mode requires execution.source_run.")
    if execution["mode"] != "train_evaluate" and execution["resume"]:
        raise ValueError("Resume applies only to train_evaluate.")
    if not value["saving"]["checkpoints"] and execution["resume"]:
        raise ValueError("Resume requires retained checkpoints.")
    experiment_parameters(value)
    return copy.deepcopy(value)


def merge_parameters(defaults, overrides):
    if not isinstance(overrides, dict):
        raise ValueError("Parameter overrides must be a JSON object.")
    result = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if key not in result:
            raise ValueError(f"Unknown model parameter: {key}")
        original = result[key]
        if isinstance(original, dict):
            value = merge_parameters(original, value)
        elif isinstance(original, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean.")
        elif isinstance(original, (int, float)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number.")
            if isinstance(original, int) and not isinstance(value, int):
                raise ValueError(f"{key} must be an integer.")
        elif not isinstance(value, type(original)):
            raise ValueError(f"Invalid parameter type: {key}")
        result[key] = value
    return result


def resolve_configuration(source, parameters):
    grid = parameters["depth_grid_size"]
    if type(grid) is not int or grid < 1:
        raise ValueError("depth_grid_size must be a positive integer.")
    ratio = parameters["localba_fixed_ratio"]
    if type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError("localba_fixed_ratio must be finite and strictly between zero and one.")
    scaler = parameters["init_proba_scaler"]
    if type(scaler) not in (int, float) or not math.isfinite(scaler) or scaler <= 0:
        raise ValueError("init_proba_scaler must be positive and finite.")
    epochs = parameters["finetune_epochs"]
    if type(epochs) is not int or epochs < 0:
        raise ValueError("finetune_epochs must be a nonnegative integer.")
    floor = parameters["min_displacement_floor_px"]
    if type(floor) not in (int, float) or not math.isfinite(floor) or floor <= 0:
        raise ValueError("min_displacement_floor_px must be a positive finite number.")
    bootstrap = {name: parameters[f"bootstrap_{name}"]
                 for name in ("strategy", "pool_size", "pool_step", "diversity_weight")}
    supported_strategies = STRATEGIES + WINDOW_STRATEGIES + (GEOMETRY_STRATEGY,)
    if bootstrap["strategy"] not in supported_strategies:
        raise ValueError(f"bootstrap_strategy must be one of {supported_strategies}.")
    window_plan = None
    window_scoring = resolve_scoring(parameters["bootstrap_window_scoring"])
    geometry = resolve_geometry(parameters["bootstrap_geometry"])
    if bootstrap["strategy"] != GEOMETRY_STRATEGY and parameters["bootstrap_geometry"] != GEOMETRY_DEFAULTS:
        raise ValueError("Geometry overrides require the geometry_rerank strategy.")
    if bootstrap["strategy"] in WINDOW_STRATEGIES + (GEOMETRY_STRATEGY,):
        if not parameters["bootstrap_plan_file"]:
            raise ValueError("Window selection requires a frozen training-only bootstrap_plan_file.")
        window_plan = load_plan(parameters["bootstrap_plan_file"])
    elif parameters["bootstrap_plan_file"]:
        raise ValueError("bootstrap_plan_file is only valid for window selection.")
    if window_scoring is not None and window_plan is None:
        raise ValueError("Refined window scoring requires a window selection strategy and frozen plan.")
    if window_scoring is not None and bootstrap["strategy"] == GEOMETRY_STRATEGY:
        raise ValueError("Geometry reranking uses frozen candidate objectives, not window-scoring overrides.")
    for name in ("pool_size", "pool_step"):
        if type(bootstrap[name]) is not int or bootstrap[name] < (2 if name == "pool_size" else 1):
            raise ValueError(f"bootstrap_{name} must be a positive integer with a valid candidate budget.")
    weight = bootstrap["diversity_weight"]
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("bootstrap_diversity_weight must be positive and finite.")
    schedule = parameters["observation_schedule"]
    if schedule not in ("replace_steps", "additional_epochs", "keyframe_control"):
        raise ValueError("Unknown observation_schedule.")
    observations = {"enabled": parameters["observation_replay"], "schedule": schedule,
                    **{name: parameters[f"observation_{name}"] for name in (
                        "fraction", "min_inliers", "min_inlier_ratio", "min_coverage",
                        "min_support_views", "min_support_inliers", "median_error_ratio")},
                    "policy_version": ("native-map-pnp-observations-fixed-budget-v1" if schedule == "replace_steps"
                                       else "native-map-pnp-observations-random-epochs-v1")}
    if type(observations["enabled"]) is not bool:
        raise ValueError("observation_replay must be a boolean.")
    for name in ("min_inliers", "min_support_views", "min_support_inliers"):
        if type(observations[name]) is not int or observations[name] < 1:
            raise ValueError(f"observation_{name} must be a positive integer.")
    for name in ("fraction", "min_inlier_ratio", "min_coverage", "median_error_ratio"):
        value = observations[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"observation_{name} must be in (0, 1].")
    if observations["enabled"] and (bootstrap["strategy"] != "native" or parameters["lr_colour_corr"] != 0):
        raise ValueError("Observation replay requires native initialization and disabled colour correction.")
    supplementation = {"mode": parameters["supplement_mode"], "fraction": parameters["supplement_fraction"],
                       "source_round": parameters["supplement_source_round"], "version": VERSION,
                       **{k: parameters[f"supplement_{k}"] for k in
                          ("strategy", "translation_fraction", "rotation_degrees", "inlier_saturation")},
                       "quality": {k: v for k, v in observations.items() if k.startswith("min_") or k == "median_error_ratio"}}
    if supplementation["strategy"] not in SUPPLEMENT_STRATEGIES:
        raise ValueError(f"supplement_strategy must be one of {SUPPLEMENT_STRATEGIES}.")
    for name in ("translation_fraction", "rotation_degrees", "inlier_saturation"):
        value = supplementation[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"supplement_{name} must be positive and finite.")
    if supplementation["mode"] not in MODES:
        raise ValueError(f"supplement_mode must be one of {MODES}.")
    fraction, source_round = supplementation["fraction"], supplementation["source_round"]
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("supplement_fraction must be finite and in (0, 1].")
    if type(source_round) is not int or source_round < 0 or ((source_round > 0) != (supplementation["mode"] == "keyframe_control")):
        raise ValueError("Only keyframe_control requires a positive supplement_source_round.")
    if supplementation["mode"] != "off" and (bootstrap["strategy"] != "native" or observations["enabled"]):
        raise ValueError("Keyframe supplementation requires native initialization and disabled observation replay.")
    args_module = load_module(source / "args.py", "part2_i3dgs_args")
    original_argv = sys.argv
    try:
        sys.argv = ["i3dgs", "-s", "__TRAIN_RGB_ONLY__", "-m", "__MODEL_ARTIFACTS__"]
        configuration = vars(args_module.get_args())
    finally:
        sys.argv = original_argv
    for name, value in parameters.items():
        if name in ("finetune_epochs", "min_displacement_floor_px") or name.startswith(("bootstrap_", "observation_", "supplement_")):
            continue
        if name not in configuration:
            raise ValueError(f"Unknown official i3dgs parameter: {name}")
        configuration[name] = value
    configuration.update(test_hold=-1, test_frequency=-1, eval_poses=False, use_colmap_poses=False,
                         viewer_mode="none", keep_alive=False, shuffle=False, downsampling=1.0,
                         start_at=0, save_every=-1, save_keyframes=False, num_loader_threads=4,
                         save_at_finetune_epoch=[epochs] if epochs else [])
    versions = {}
    for package in ("torch", "torchvision", "numpy", "opencv-python", "cupy-cuda12x", "xformers", "lpips"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    resolved = {"upstream_commit": UPSTREAM_COMMIT, "upstream": configuration,
            "adapter": {"input_max_dimension": 640, "input_resize": "lanczos",
                        "waymo_undistortion": True, "heldout_pose_fitting": False,
                        "adapter_version": "paired-official-gpu-v15",
                        "keyframe_supplementation": supplementation,
                        "keyframe_diagnostics": "native-keyframe-observer-v1",
                        "observation_replay": observations,
                        "gaussian_rng_seed_policy": "experiment-seed",
                        "finetune_epochs": epochs,
                        "min_displacement_floor_px": float(floor),
                        "bootstrap_selection": {**bootstrap, "policy_version": "paired-prefix-graph-v1",
                                                "match_rng": "seed-and-image-pair-sha256",
                                                "anchor_attempt_limit": 32,
                                                "coverage_grid": 8, "spread_saturation_floors": 4},
                        "pretrained_sha256": WEIGHTS, "da3_commit": DA3_COMMIT,
                        "megaloc_commit": MEGALOC_COMMIT, "mono_depth_sha256": MONO_SHA256,
                        "megaloc_aggregation_dtype": "float32",
                        "bootstrap_shape_policy": "actual-upstream-selected-camera-count",
                        "pose_export": "analytic-rigid-inverse",
                        "runtime_versions": versions}}
    if window_plan is not None:
        resolved["adapter"]["bootstrap_selection"].update(
            policy_version=WINDOW_VERSION, window_plan=window_plan,
            objective="sum(mean(normalized_log_laplacian_variance,feature_grid_coverage)) + "
                      "sum(mean(inlier_count/num_kpts,matched_grid_coverage,capped_displacement_bonus))",
            sharpness_percentiles=[10, 90], displacement_saturation_floors=2,
            feasibility="native_raw_seed_then_incremental_count_and_displacement_gates_plus_robust_min_match_count",
            tie_break="earliest_input_rank_path", unused_prefix_policy="discard_no_extra_shelf")
        if window_scoring is not None:
            resolved["adapter"]["bootstrap_selection"].update(
                window_scoring=window_scoring,
                objective="sum(weighted_image_quality-anchor_rank_penalty) + "
                          "sum(sqrt(saturated_robust_match_count*matched_grid_coverage))")
        if bootstrap["strategy"] == GEOMETRY_STRATEGY:
            resolved["adapter"]["bootstrap_selection"].update(
                policy_version=geometry["version"], geometry=geometry,
                objective="multi_candidate_diagnostic_geometry_with_guarded_native_membership_fallback")
    return resolved
