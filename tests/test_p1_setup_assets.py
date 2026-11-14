import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from p1_setup_assets import prepare
from p1_initialize import checkpoint_path


class AssetTests(unittest.TestCase):
    def fixture(self, root):
        items = []
        for repo, filename in [('facebook/VGGT-1B','model.safetensors'),
                               ('facebook/VGGT-Omega','vggt_omega_1b_416_reproduce.pt'),
                               ('depth-anything/DA3-GIANT-1.1','config.json'),
                               ('depth-anything/DA3-GIANT-1.1','model.safetensors'),
                               ('torchvision/VGG16','vgg16-397923af.pth')]:
            path = root/'checkpoints'/repo.replace('/', '--')/filename
            path.parent.mkdir(parents=True, exist_ok=True)
            data = ('fixture '+filename).encode()
            path.write_bytes(data)
            items.append({'repo':repo,'file':filename,'path':path.relative_to(root).as_posix(),
                          'revision':'fixture','size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        (root/'configs').mkdir()
        (root/'configs/part1-assets-lock.json').write_text(json.dumps({'assets':items}))
        return items

    def test_verified_asset_inventory_is_consumable_and_metric_copy_is_independent(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            items = self.fixture(root)
            result = prepare(root)
            self.assertEqual(result['status'], 'verified')
            for method,item in zip(['vggt','omega'],items):
                path,digest = checkpoint_path(root,method)
                self.assertEqual(path,root/item['path'])
                self.assertEqual(digest,item['sha256'])
            metric = root/'cache/torch/hub/checkpoints/vgg16-397923af.pth'
            self.assertEqual(metric.read_bytes(),(root/items[-1]['path']).read_bytes())
            self.assertFalse(metric.samefile(root/items[-1]['path']))

    def test_wrong_content_never_creates_verified_inventory(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            items = self.fixture(root)
            path = root/items[0]['path']
            path.write_bytes(b'x'*path.stat().st_size)
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                prepare(root)
            self.assertFalse((root/'configs/reusable-assets.json').exists())

    def test_missing_weight_is_not_downloaded_without_explicit_flag(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            items = self.fixture(root)
            (root/items[0]['path']).unlink()
            with self.assertRaises(FileNotFoundError):
                prepare(root)
            self.assertFalse((root/'configs/reusable-assets.json').exists())


if __name__ == '__main__':
    unittest.main()
