"""Single public entry point: edit EXPERIMENT, or use the small CLI overrides."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

# All user-facing experiment switches live here. Implementations are independent.
EXPERIMENT = {
    "preset": "tuned",                  # baseline | tuned
    "parameter_overrides": {},          # Official numerical parameters only
    "seed": 42,
    "evaluation_split": "validation",   # validation | test
    "gpu": 0,
    "initialization": {
        "strategy": "native",           # native | buffered_reliable | buffered_diverse
                                       # window_greedy | window_dp | geometry_rerank
        "pool_size": 30,
        "pool_step": 10,
        "diversity_weight": 0.25,
        "plan_file": "",                # Frozen training-only plan for window/geometry methods
        "window_scoring": {},           # Partial overrides of config.py defaults
        "geometry": {},
    },
    "keyframe_supplement": {
        "enabled": False,
        "mode": "geometry",             # geometry | keyframe_control
        "strategy": "temporal_coverage", # chronological | temporal_coverage | pose_coverage | quality_coverage
        "fraction": 0.25,
        "source_round": 0,              # Earlier treatment run, for matched-step control only
    },
    "nonkeyframe_replay": {
        "enabled": False,
        "schedule": "additional_epochs", # additional_epochs | replace_steps | keyframe_control
        "fraction": 0.25,
        "sampling": "with_replacement",
        "min_inliers": 100,
        "min_inlier_ratio": 0.5,
        "min_coverage": 0.25,
        "min_support_views": 2,
        "min_support_inliers": 30,
        "median_error_ratio": 0.5,
    },
    "execution": {
        "mode": "train_evaluate",        # train_evaluate | evaluate_only | plot_only
        "source_run": None,
        "resume": False,
        "dry_run": False,
    },
    "saving": {
        "checkpoints": True,
        "all_rendered_images": False,
        "diagnostics": True,
    },
    "plotting": {
        "enabled": True,
        "image_comparison": True,
        "metric_comparison": True,
        "compare_with_run": None,
    },
}


def main(argv=None):
    from config import validate_experiment
    from runtime import CACHE, plan_experiment, execute_experiment
    from dataset import PART2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("baseline", "tuned"))
    parser.add_argument("--evaluation-split", choices=("validation", "test"))
    parser.add_argument("--mode", choices=("train_evaluate", "evaluate_only", "plot_only"))
    parser.add_argument("--source-run", type=int)
    parser.add_argument("--round", type=int, help="Optional new run ID; existing IDs are never overwritten.")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--parameters", type=Path, help="JSON numerical-parameter overrides.")
    parser.add_argument("--compare-with-run", type=int)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--dry-run", action="store_true", default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--upstream-dir", type=Path, default=CACHE / "upstream" / "i3dgs")
    parser.add_argument("--reference-dir", type=Path, default=CACHE / "references-v3")
    parser.add_argument("--artifact-root", type=Path, default=CACHE / "experiments")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args(argv)
    experiment = copy.deepcopy(EXPERIMENT)
    for key in ("preset", "evaluation_split", "gpu"):
        value = getattr(args, key)
        if value is not None:
            experiment[key] = value
    for key in ("mode", "source_run", "resume", "dry_run"):
        value = getattr(args, key)
        if value is not None:
            experiment["execution"][key] = value
    if args.compare_with_run is not None:
        experiment["plotting"]["compare_with_run"] = args.compare_with_run
    if args.no_plots:
        experiment["plotting"]["enabled"] = False
    try:
        if args.parameters:
            experiment["parameter_overrides"] = json.loads(args.parameters.read_text())
        experiment = validate_experiment(experiment)
        if args.round is not None and args.round <= 0:
            raise ValueError("round must be positive.")
        if args.timeout <= 0:
            raise ValueError("timeout must be positive.")
        if experiment["execution"]["mode"] == "plot_only":
            from evaluation import compare_round, compare_runs
            from plotting import plot_run
            number = experiment["execution"]["source_run"]
            compare_round(PART2, number)
            if experiment["plotting"]["compare_with_run"] is not None:
                compare_runs(PART2, number, experiment["plotting"]["compare_with_run"])
            if experiment["execution"]["dry_run"]:
                print(json.dumps({"mode": "plot_only", "source_run": number,
                                  "training": False, "writes": False}, indent=2))
            else:
                plot_run(number, experiment["plotting"])
            return 0
        plan = plan_experiment(experiment, args)
        if experiment["execution"]["dry_run"]:
            print(json.dumps(plan["summary"], indent=2))
            return 0
        return execute_experiment(plan, args.timeout)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
