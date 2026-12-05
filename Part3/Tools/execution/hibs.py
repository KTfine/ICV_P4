"""Run all five frozen Sparse/test experiments without touching previous runs."""
from pathlib import Path
import time
from Part3.Tools.records.storage import read_json, write_json, write_csv, digest
from Part3.Tools.configs.hibs import BACKBONE, EXPERIMENT

def worker(scene, *, workspace, public):
    from Part3.Tools.execution.hibs_environment import configure
    p2 = configure()
    import torch
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    workspace = Path(workspace)
    public = Path(public)
    public.mkdir(parents=True, exist_ok=True)
    record = read_json(workspace / 'record.json')
    from Part3.Tools.models.hibs import build, HeldoutRenderer
    with p2['runtime'].upstream_context(BACKBONE):
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model = build(record, workspace)
        state = model.reconstruct(record['input_ids'], started, 42)
        torch.cuda.synchronize()
        state.update(total_seconds=time.perf_counter() - started, peak_vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        checkpoint = Path(state['reconstruction_diagnostics']['checkpoint'])
        required = ('hierarchy.ply', 'hierarchy_shape.npz', 'metadata.json', 'appearance.pt')
        for name in required:
            if not (checkpoint / name).is_file():
                raise FileNotFoundError(f'Incomplete HIBS checkpoint: {checkpoint / name}')
        from hibs.scene import HibsSceneModel
        from types import SimpleNamespace
        with torch.no_grad():
            keyframe = model.scene.keyframes[0]
            view = keyframe.get_Rt().T.contiguous()
            before = model.scene.apply_compensation(keyframe, model.scene.render(model.scene.width, model.scene.height, view)['render']).clone()
            reloaded = HibsSceneModel.from_scene(str(checkpoint), SimpleNamespace(**model.hibs_configuration['upstream']))
            after = reloaded.render(model.scene.width, model.scene.height, view)['render']
            after = reloaded.ppisp(after.permute(1, 2, 0).contiguous(), camera_idx=0, frame_idx=keyframe.index).permute(2, 0, 1).clamp(0, 1)
            maximum = float((before - after).abs().max())
            mean = float((before - after).abs().mean())
            if maximum > 0.002 or mean > 2e-05:
                raise RuntimeError(f'HIBS checkpoint reload mismatch: max={maximum}, mean={mean}')
            del reloaded, before, after
        state['checkpoint_reload_error'] = {'maximum': maximum, 'mean': mean}
        write_json(workspace / 'training.json', state)
        primitive_count = model.scene.hierarchy.active_gaussians_count
        renderer = HeldoutRenderer(model.scene, record)
        evaluation_start = time.perf_counter()
        scoring = workspace / 'test'
        scoring.mkdir(exist_ok=True)
        result = p2['evaluation'].evaluate_scene(renderer, state, record, scoring)
        audit = read_json(scoring / 'evaluation.json')
        result['metrics'].update(beta_primitive_count=primitive_count, evaluation_seconds=time.perf_counter() - evaluation_start)
        result.update(dataset=scene, method='Official HIBS components + tuned i3dgs', evaluated_images=len(record['eval_ids']), input_images=len(record['input_ids']), checkpoint=str(checkpoint), checkpoint_hashes={n: digest(checkpoint / n) for n in required}, protocol={**EXPERIMENT, "evaluation_split":record["evaluation_split"]}, parameters=model.hibs_configuration, provenance=record['provenance'], per_image=audit['per_frame_scores'], training=state, appearance_interpolation=renderer.appearance_audit, evaluation_adapter='opencv-integer-centers-to-beta-half-centers-v1', evaluation_code_sha256=digest(Path(__file__).resolve().parents[1] / 'models/hibs.py'))
        write_json(public / 'results.json', result)
        write_csv(public / 'per_image.csv', result['per_image'])
        from Part1.Tools.records.checkpoints import publish
        publish(record['retained_checkpoint_dir'], {name: checkpoint / name for name in required})
        import shutil
        shutil.copy2(scoring / 'preview.png', public / 'preview.png')
        print(f"Completed {scene}: {result['metrics']}", flush=True)
