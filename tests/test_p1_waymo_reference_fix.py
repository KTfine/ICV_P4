"""Synthetic calibration-chain and immutable-manifest checks; no real data used."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import p1_waymo_reference_fix as fix


def pose(angles, translation):
    x, y, z = angles
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    X = np.array([[1., 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1., 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.]])
    result = np.eye(4); result[:3, :3] = Z @ Y @ X; result[:3, 3] = translation
    return result


def calibration_text(Tr):
    return 'fx: 700\nTr_velo_to_cam: ' + ' '.join(f'{n:.17g}' for n in Tr[:3].ravel()) + '\n'


def synthetic_fixture(root):
    source = root/'data/part1-waymo-v2/waymo-405841'
    images = source/'images'; images.mkdir(parents=True)
    calibration = root/'data/course/405841/FRONT/calib'; calibration.mkdir(parents=True)
    camera_extrinsic = pose((.03, -.02, .05), (1.7, -.1, 1.4))
    Tr = np.linalg.inv(camera_extrinsic)
    Q4 = np.eye(4); Q4[:3, :3] = fix.Q
    frames = []
    for i in range(199):
        name = f'{i:06d}.png'
        image = images/name
        # No image decoding occurs in a reference-only conversion. Unique small
        # byte fixtures make accidental writes/copies visible to these tests.
        image.write_bytes(f'image fixture {i}'.encode())
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        (calibration/f'{i:06d}.txt').write_text(calibration_text(Tr), encoding='utf-8')
        converted_vehicle = pose((0., .001*i, .002*i), (.1*i, .01*i, 0.)) @ np.linalg.inv(Q4)
        frames.append({'frame_id': i, 'name': name, 'image_path': str(image), 'source_path': str(image),
            'image_sha256': digest, 'source_sha256': digest,
            'image_pixel_sha256': digest, 'source_pixel_sha256': digest,
            'width': 1920, 'height': 1280, 'K': [[700, 0, 960], [0, 700, 640], [0, 0, 1]],
            'K_ref': [[700, 0, 960], [0, 700, 640], [0, 0, 1]],
            'c2w': converted_vehicle.tolist(), 'c2w_ref': converted_vehicle.tolist(),
            'split': 'test' if i % 10 == 5 else 'val' if i % 10 == 8 else 'train',
            'sparse_input': i % 10 == 0, 'source_timestamp': i*100000})
    manifest = {'schema_version': 2, 'scene': 'waymo-405841', 'frames': frames,
        'width': 1920, 'height': 1280, 'K_ref': frames[0]['K_ref'],
        'preprocessing': {'operation': 'calibrated_undistortion', 'unchanged': [1, 2, 3]},
        'split_counts': {'train': 159, 'val': 20, 'test': 20}, 'excluded_count': 0,
        'content_group_audit': {'excluded_frames': [], 'excluded_count': 0, 'marker': 'preserved'},
        'reference_provenance': {'source': 'synthetic fixture', 'metric_units': 'synthetic'}}
    source_manifest = source/'scene.json'
    source_manifest.write_bytes(fix.json_bytes(manifest))
    (source/'diagnostics').mkdir()
    (source/'diagnostics/geometry.json').write_text('{"old_diagnostic": true}', encoding='utf-8')
    return source_manifest, calibration, manifest, Tr


class CalibrationChainTests(unittest.TestCase):
    def test_vehicle_camera_chain_equals_converted_vehicle_right_composition(self):
        world_vehicle = pose((.2, -.3, .4), (17., -9., 2.))
        camera_to_vehicle = pose((-.1, .07, -.02), (1.8, -.2, 1.5))
        vehicle_to_raw_camera = np.linalg.inv(camera_to_vehicle)
        Q4 = np.eye(4); Q4[:3, :3] = fix.Q
        converted_vehicle = world_vehicle @ np.linalg.inv(Q4)
        expected_camera = world_vehicle @ camera_to_vehicle @ np.linalg.inv(Q4)
        actual = converted_vehicle @ fix.fixed_delta(vehicle_to_raw_camera)
        np.testing.assert_allclose(actual, expected_camera, atol=1e-13)
        # Verify a physical camera point lands at the same world position.
        point_cv = np.array([.2, -.3, 7., 1.])
        np.testing.assert_allclose(actual @ point_cv,
            world_vehicle @ camera_to_vehicle @ np.linalg.inv(Q4) @ point_cv, atol=1e-13)

    def test_world_recentering_commutes_with_local_extrinsic_composition(self):
        vehicle = pose((.3, .2, -.5), (1000., -2000., 4.))
        Tr = np.linalg.inv(pose((.01, -.1, .07), (1.2, -.4, 1.5)))
        delta = fix.fixed_delta(Tr)
        world_shift = np.eye(4); world_shift[:3, 3] = [-1000., 2000., -4.]
        np.testing.assert_allclose((world_shift @ vehicle) @ delta,
                                   world_shift @ (vehicle @ delta), atol=1e-12)
        self.assertGreater(np.linalg.norm(((world_shift @ vehicle) @ delta)[:3, 3]), .1)

    def test_full_rotation_translation_and_right_side_are_necessary(self):
        original = pose((.4, -.2, .1), (20., -3., 5.))
        Tr = np.linalg.inv(pose((.07, -.09, .03), (1.4, .2, 1.6)))
        delta = fix.fixed_delta(Tr)
        expected = original @ delta
        self.assertGreater(np.linalg.norm(delta @ original - expected), .1)
        translation_only = np.eye(4); translation_only[:3, 3] = delta[:3, 3]
        self.assertGreater(np.linalg.norm(original @ translation_only - expected), .05)
        # Earlier -Q*t lever-arm approximation omits A.T when A is nonidentity.
        self.assertGreater(np.linalg.norm(delta[:3, 3] - (-fix.Q @ Tr[:3, 3])), .01)

    def test_invalid_or_duplicate_calibration_is_rejected(self):
        bad = np.eye(4); bad[0, 0] = -1
        with self.assertRaisesRegex(ValueError, 'proper'):
            fix.parse_extrinsic(calibration_text(bad))
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            fix.parse_extrinsic(calibration_text(np.eye(4))*2)


class ManifestImmutabilityTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(__file__).resolve().parents[1]/'tmp'
        tmp.mkdir(exist_ok=True)
        self.folder = tempfile.TemporaryDirectory(prefix='waymo-reference-fix-test-', dir=tmp)
        self.root = Path(self.folder.name).resolve()

    def tearDown(self):
        self.folder.cleanup()

    def test_only_reference_changes_no_image_copy_or_old_geometry_reuse(self):
        source, calibration, manifest, Tr = synthetic_fixture(self.root)
        original = copy.deepcopy(manifest)
        source_before = source.read_bytes()
        old_hashes = {str(p): fix.file_hash(p) for p in self.root.rglob('*') if p.is_file()}
        destination = self.root/'data/part1-waymo-v3'
        report = fix.generate(self.root, source, calibration, destination)
        scene = destination/'waymo-405841'
        actual = json.loads((scene/'scene.json').read_text(encoding='utf-8'))
        self.assertEqual(len(actual['frames']), 199)
        delta = fix.fixed_delta(Tr)
        for before, after in zip(original['frames'], actual['frames']):
            np.testing.assert_allclose(after['c2w_ref'], np.asarray(before['c2w_ref']) @ delta, atol=1e-12)
            self.assertEqual(after['c2w'], after['c2w_ref'])
            self.assertEqual({k: v for k, v in before.items() if k not in ('c2w', 'c2w_ref')},
                             {k: v for k, v in after.items() if k not in ('c2w', 'c2w_ref')})
        self.assertEqual(actual['preprocessing'], original['preprocessing'])
        self.assertEqual(actual['split_counts'], original['split_counts'])
        self.assertEqual(source.read_bytes(), source_before)
        for path, before in old_hashes.items():
            self.assertEqual(fix.file_hash(Path(path)), before)
        self.assertFalse((scene/'images').exists())
        self.assertFalse((scene/'diagnostics').exists())
        self.assertEqual(len(report['inputs']['calibrations']), 199)
        self.assertEqual(fix.file_hash(scene/'scene.json'), report['outputs']['manifest_sha256'])
        backup = json.loads((scene/'reference-poses-before.json').read_text(encoding='utf-8'))
        self.assertEqual(backup['frames'][37]['c2w_ref'], original['frames'][37]['c2w_ref'])
        split = json.loads((scene/'splits.json').read_text(encoding='utf-8'))
        self.assertEqual(split['test'], [f['name'] for f in original['frames'] if f['split']=='test'])
        with self.assertRaises(FileExistsError):
            fix.generate(self.root, source, calibration, destination)
        with self.assertRaisesRegex(ValueError, 'second time'):
            fix.apply_reference_transform(actual, delta)

    def test_one_changed_frame_extrinsic_rejected_without_output(self):
        source, calibration, manifest, Tr = synthetic_fixture(self.root)
        changed = Tr.copy(); changed[0, 3] += .001
        (calibration/'000050.txt').write_text(calibration_text(changed), encoding='utf-8')
        destination = self.root/'data/part1-waymo-v3'
        with self.assertRaisesRegex(ValueError, 'changes across frames'):
            fix.generate(self.root, source, calibration, destination)
        self.assertFalse(destination.exists())
        self.assertEqual(json.loads(source.read_text(encoding='utf-8')), manifest)


if __name__ == '__main__':
    unittest.main()
