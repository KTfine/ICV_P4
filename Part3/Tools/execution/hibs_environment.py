"""Isolated extension search paths and read-only official-source checks."""
import hashlib
import os
import sys
from Part3.Tools.data.dataset import part2_modules
from Part3.Tools.records.storage import read_json
from Part3.Tools.configs.hibs import ASSETS, UPSTREAM, BACKBONE, I3DGS_COMMIT, HIBS_COMMIT, PPISP_COMMIT


def configure_paths():
    p2 = part2_modules()
    p2["runtime"].configure_environment()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    # Extensions are installed here, leaving the existing Part 2/3 environment intact.
    for path in (ASSETS / "site-packages", UPSTREAM):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import hibs
    # Use the same pinned backbone for both Git checkouts and retained exports.
    hibs.I3DGS = str(BACKBONE)
    for path in (BACKBONE, BACKBONE/'submodules/Depth-Anything-V2'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return p2


def configure():
    p2 = configure_paths()
    # The official package puts its pinned i3dgs before the HIBS train.py entry.
    p2["runtime"].verify_source(BACKBONE, I3DGS_COMMIT, require_submodules=True)
    p2["runtime"].verify_assets(BACKBONE)
    for root, revision in ((UPSTREAM,HIBS_COMMIT), (ASSETS / "upstream/ppisp",PPISP_COMMIT)):
        if (root/'.git').exists():
            p2['runtime'].verify_source(root, revision)
            continue
        manifest = read_json(root / "source_manifest.json")
        if manifest.get('commit') != revision:
            raise ValueError(f'Official source revision changed: {root}')
        for entry in manifest.get("files", manifest.get("tree", [])):
            if entry.get("type", "blob") != "blob":
                continue
            path = root / entry["path"]
            if not path.is_file():
                if entry["path"].endswith((".png", ".jpg", ".webp")):
                    continue
                raise FileNotFoundError(path)
            data = path.read_bytes()
            actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            if actual != entry["sha"]:
                raise ValueError(f"Official source changed: {path}")
    import torch
    if torch.__version__ != "2.7.1+cu128" or not torch.cuda.is_available():
        raise RuntimeError("Use the existing CUDA 12.8 Part 3 runtime and isolated HIBS extensions.")
    import faster_beta_splatting
    import ppisp
    from hibs import env
    env.configure(seed=42)
    p2["runtime"].seed_everything(42)
    return p2
