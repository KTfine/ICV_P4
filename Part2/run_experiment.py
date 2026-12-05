"""Single public entry point: edit EXPERIMENT, or use the small CLI overrides."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

# All user-facing experiment switches live here. Implementations are independent.
EXPERIMENT = {
    "preset": "tuned",                  # baseline | tuned
    "datasets": "all",                  # all | course | bonus
    "seed": 42,
    "evaluation_split": "test",   # validation | test
    "gpu": 0,
    "execution": {
        "mode": "train_evaluate",        # train_evaluate | evaluate_only | plot_only
        "source_run": None,
        "resume": False,
        "dry_run": False,
    },
    "saving": {
        "checkpoints": True,
        "all_rendered_images": False,     # Always score every held-out image; retain fixed previews by default.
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
    from Part2.Tools.configs.settings import validate_experiment
    from Part2.Tools.execution.runtime import CACHE
    from Part2.Tools.execution.experiment import plan_experiment, execute_experiment
    from Part2.Tools.data.dataset import PART2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Rebuild tables and figures from the current Result CSVs; no training.")
    parser.add_argument("--datasets", choices=("all", "course", "bonus"))
    parser.add_argument("--publish-run", type=int, help="Publish verified completed worker outputs after an interrupted reporting step; no training.")
    parser.add_argument("--preset", choices=("baseline", "tuned"))
    parser.add_argument("--evaluation-split", choices=("validation", "test"))
    parser.add_argument("--mode", choices=("train_evaluate", "evaluate_only", "plot_only"))
    parser.add_argument("--source-run", type=int)
    parser.add_argument("--round", type=int, help="Optional new run ID; existing IDs are never overwritten.")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--compare-with-run", type=int)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--dry-run", action="store_true", default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--upstream-dir", type=Path, default=CACHE / "upstream" / "i3dgs")
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--artifact-root", type=Path, default=CACHE / "experiments")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args(argv)
    if args.publish_run is not None:
        if args.dry_run:
            print(json.dumps({'mode':'publish','run':args.publish_run,'training_started':False,'writes':False}))
            return 0
        from Part2.Tools.records.reporting import publish_completed
        print(json.dumps(publish_completed(args.publish_run, plots=not args.no_plots),indent=2))
        return 0
    if args.report:
        if args.dry_run:
            print(json.dumps({"mode":"report","writes":False,"training_started":False,"source":"Part2/Result"}))
            return 0
        from Part2.Tools.records.reporting import refresh
        result=refresh(plots=not args.no_plots)
        from Part1.Evaluation.project_readme import build
        build()
        print(json.dumps(result,indent=2))
        return 0
    experiment = copy.deepcopy(EXPERIMENT)
    for key in ("preset", "datasets", "evaluation_split", "gpu"):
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
        experiment = validate_experiment(experiment)
        if args.round is not None and args.round <= 0:
            raise ValueError("round must be positive.")
        if args.timeout <= 0:
            raise ValueError("timeout must be positive.")
        if experiment["execution"]["mode"] == "plot_only":
            from Part2.Tools.metrics.evaluation import compare_round, compare_runs
            from Part2.Evaluation.generate import plot_run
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
