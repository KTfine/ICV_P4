"""Frozen Part 1 scene scope and native manifest locations."""
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[3]
COURSE_SCENES=('waymo-405841','dl3dv-2','re10k-1')
BONUS_SCENES=('mip360-counter','mip360-garden')
SCENES=COURSE_SCENES+BONUS_SCENES
METHODS=('colmap','vggt','omega','da3')
from Part1.Tools.data.references import prepared_manifest_path
MANIFESTS={scene:prepared_manifest_path(scene) for scene in SCENES}


TRAINING_ITERATIONS = 15000
COMPARISON_ITERATION = 3000
VALIDATION_ITERATIONS = (*range(200, COMPARISON_ITERATION + 1, 200),
                         5000, 7000, 9000, 11000, 13000, 15000)
TRAINING = {
    "iterations": TRAINING_ITERATIONS, "position_lr_max_steps": 30000,
    "lambda_dssim": 0.2, "densify_from_iter": 500, "densify_until_iter": 15000,
    "densification_interval": 100, "depth_l1_weight_init": 0.0,
    "depth_l1_weight_final": 0.0, "exposure_lr_init": 0.0, "exposure_lr_final": 0.0,
}


def selected_scenes(scope, split='test'):
    groups={'all':SCENES,'course':COURSE_SCENES,'bonus':BONUS_SCENES}
    if scope not in groups:raise ValueError('Choose all, course or bonus datasets.')
    if split=='val' and scope!='course':raise ValueError('Counter/Garden have no validation partition.')
    return groups[scope]
