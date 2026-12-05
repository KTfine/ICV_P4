"""DA3 depth inference for registered Sparse training cameras."""
from pathlib import Path
from Part1.Tools.configs.paths import PRETRAINED
import json
import numpy as np
from Part3.Tools.configs.settings import CACHE
from Part3.Tools.records.storage import write_json

def prepare_depth(request_file):
    """Run in the existing i3dgs environment; input is training-only metadata."""
    import torch
    import cv2
    from depth_anything_3.api import DepthAnything3
    request = json.loads(Path(request_file).read_text())
    torch.manual_seed(42)
    torch.set_num_threads(4)
    views = request['views']
    model = DepthAnything3.from_pretrained(str(PRETRAINED / 'DA3-BASE')).to('cuda').eval()
    ext = np.stack([np.linalg.inv(np.array(v['c2w'])) for v in views]).astype(np.float32)
    intr = np.stack([v['K'] for v in views]).astype(np.float32)
    prediction = model.inference([v['image_path'] for v in views], extrinsics=ext, intrinsics=intr, align_to_input_ext_scale=True, process_res=request['resolution'], process_res_method='upper_bound_resize')
    for i, view in enumerate(views):
        dh, dw = prediction.depth[i].shape
        expected = intr[i].copy()
        expected[0] *= dw / view['width']
        expected[1] *= dh / view['height']
        if not np.allclose(expected, prediction.intrinsics[i], atol=1.5):
            raise ValueError('DA3 preprocessing introduces a camera transform not handled by depth resizing.')
        depth = cv2.resize(prediction.depth[i], (view['width'], view['height']), interpolation=cv2.INTER_LINEAR)
        if not np.isfinite(depth).all() or (depth <= 0).any():
            raise ValueError('Invalid DA3 reference depth.')
        np.save(view['depth_path'], depth.astype(np.float32))
    write_json(Path(request_file).with_name('depth_complete.json'), {'source': 'DA3-BASE', 'input_ids': [v['id'] for v in views], 'camera_source': 'estimated Sparse training cameras', 'depth_scale': 'aligned to input cameras'})
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth-request', type=Path, required=True)
    prepare_depth(parser.parse_args().depth_request)
