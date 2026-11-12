"""Meaningful calibration, coordinate, and evaluation split invariants (CPU)."""
import sys
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from scipy.spatial.transform import Rotation
from p1_geometry import (camera_from_record, centered_undistortion,
                         fundamental_from_cameras, sampson_pixels,
                         split_for_index, validate_camera)
from p1_split import (assign_splits, diagnostic_pairs, image_integrity,
                      split_protocol, validate_split_isolation)


def project_tempdir():
    project = Path(__file__).resolve().parents[1]
    folder = project/'tmp'
    if not folder.resolve().is_relative_to(project):
        raise ValueError('Test temporary directory escapes the project')
    folder.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(prefix='p1-split-test-', dir=folder)


class GeometryTests(unittest.TestCase):
    def test_split_counts_and_future_sparse_views(self):
        for n, expected in [(199,(159,20,20)),(306,(245,30,31)),(279,(223,28,28))]:
            splits=[split_for_index(i) for i in range(n)]
            self.assertEqual(tuple(splits.count(s) for s in ['train','val','test']),expected)
            self.assertTrue(all(splits[i]=='train' for i in range(0,n,10)))
            self.assertTrue(all(splits[i]=='train' for i in range(0,n,30)))

    def test_normalized_intrinsics_and_xyzw(self):
        r={'fx':.8,'fy':.9,'cx':.5,'cy':.5,'cam_quat':[0,0,np.sqrt(.5),np.sqrt(.5)],'cam_trans':[1,2,3]}
        K,T=camera_from_record(r,640,480)
        np.testing.assert_allclose(K,[[512,0,320],[0,432,240],[0,0,1]])
        np.testing.assert_allclose(T@np.array([1,0,0,1]),[1,3,3,1],atol=1e-12)

    def test_reference_epipolar_geometry_not_inverse(self):
        K=np.array([[500,0,320],[0,510,240],[0,0,1.]])
        A=np.eye(4); B=np.eye(4)
        B[:3,:3]=Rotation.from_euler('xyz',[.1,.2,-.05]).as_matrix();B[:3,3]=[.5,.1,.05]
        rng=np.random.default_rng(42);X=rng.uniform([-1,-1,4],[1,1,8],size=(50,3))
        def project(c2w):
            cam=(X-c2w[:3,3])@c2w[:3,:3];uv=cam@K.T;return uv[:,:2]/uv[:,2:]
        p,q=project(A),project(B)
        good=sampson_pixels(p,q,fundamental_from_cameras(K,A,K,B))
        bad=sampson_pixels(p,q,fundamental_from_cameras(K,np.linalg.inv(A),K,np.linalg.inv(B)))
        self.assertLess(float(good.max()),1e-9)
        self.assertGreater(float(np.median(bad)),1.)

    def test_waymo_rectification_preserves_resolution_and_validity(self):
        K=np.array([[2066.697564417299,0,950.5512774150723],[0,2066.697564417299,641.1870541472169],[0,0,1.]])
        D=np.array([.036260226499726975,-.35323300768499216,.0003256378403347263,.00021755891240936618,0])
        new,mx,my=centered_undistortion(K,D,(1920,1280))
        self.assertEqual(mx.shape,(1280,1920));self.assertEqual(my.shape,(1280,1920))
        self.assertEqual(new[0,2],960);self.assertEqual(new[1,2],640)
        self.assertTrue(((mx>=0)&(mx<1919)&(my>=0)&(my<1279)).all())
        import cv2
        raw=np.array([[200.,200.],[950.,640.],[1700.,1100.]])
        rect=cv2.undistortPoints(raw[:,None,:],K,D,P=new)[:,0,:]
        rays=np.c_[rect,np.ones(3)]@np.linalg.inv(new).T
        recovered=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),K,D)[0][:,0,:]
        np.testing.assert_allclose(raw,recovered,atol=.01)

    def test_invalid_rotation_rejected(self):
        pose=np.eye(4);pose[2,2]=-1
        with self.assertRaises(ValueError):validate_camera(np.eye(3),pose)


class ContentSplitTests(unittest.TestCase):
    @staticmethod
    def frames(count=31):
        return [dict(frame_id=i, name=f'{i:05d}.png',
                     image_sha256=hashlib.sha256(f'file-{i}'.encode()).hexdigest(),
                     image_pixel_sha256=hashlib.sha256(f'rgb-{i}'.encode()).hexdigest())
                for i in range(count)]

    @staticmethod
    def duplicate(frames, ids):
        # Different PNG encodings can still represent the same exact RGB.
        for i in ids:
            frames[i]['image_pixel_sha256'] = frames[ids[0]]['image_pixel_sha256']

    def test_reencoded_pngs_have_equal_pixel_hash_and_different_file_hash(self):
        from PIL import Image, PngImagePlugin
        with project_tempdir() as tmp:
            a, b = Path(tmp)/'a.png', Path(tmp)/'b.png'
            im = Image.new('RGB', (16, 12), (31, 72, 133))
            im.save(a, compress_level=0)
            metadata = PngImagePlugin.PngInfo(); metadata.add_text('note', 'same pixels')
            im.save(b, compress_level=9, pnginfo=metadata)
            ha, hb = image_integrity(a), image_integrity(b)
            self.assertNotEqual(ha['image_sha256'], hb['image_sha256'])
            self.assertEqual(ha['image_pixel_sha256'], hb['image_pixel_sha256'])
            self.assertEqual((ha['width'], ha['height']), (16, 12))
            im.putpixel((0, 0), (32, 72, 133)); im.save(b)
            self.assertNotEqual(ha['image_pixel_sha256'], image_integrity(b)['image_pixel_sha256'])

    def test_earliest_heldout_wins_train_val_test_group(self):
        frames = self.frames()
        self.duplicate(frames, [3, 4, 5])
        result, audit = assign_splits(frames, split_protocol('content-groups', 3, 30))
        self.assertEqual([result[i]['split'] for i in (3,4,5)], ['val']*3)
        self.assertEqual(result[5]['nominal_split'], 'test')
        self.assertEqual(audit['duplicate_group_count'], 1)
        self.assertEqual(audit['encoding_variant_group_count'], 1)
        self.assertNotIn('split', frames[0])  # Caller records stay unchanged.
        self.assertEqual([f['frame_id'] for f in result], list(range(31)))

    def test_test_precedes_later_validation(self):
        frames = self.frames()
        self.duplicate(frames, [5, 8])
        result, _ = assign_splits(frames, split_protocol('content-groups', 8, 30))
        self.assertEqual([result[i]['split'] for i in (5,8)], ['test']*2)

    def test_sparse_member_forces_whole_heldout_group_to_train(self):
        frames = self.frames()
        self.duplicate(frames, [3, 5, 30])
        result, _ = assign_splits(frames, split_protocol('content-groups', 3, 30))
        self.assertEqual([result[i]['split'] for i in (3,5,30)], ['train']*3)
        self.assertTrue(result[30]['sparse_input'])
        self.assertEqual([f['frame_id'] for f in result if f['sparse_input']], [0,30])

    def test_cross_split_pixel_leak_rejected_even_with_distinct_file_hashes(self):
        frames = self.frames()
        self.duplicate(frames, [4, 5])
        with self.assertRaisesRegex(ValueError, 'crosses split'):
            assign_splits(frames, split_protocol('legacy', 3, 30))
        result, _ = assign_splits(frames, split_protocol('content-groups', 3, 30))
        result[4]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'crosses split'):
            validate_split_isolation(result)

    def test_same_file_cannot_claim_different_pixels(self):
        frames = self.frames()
        frames[5]['image_sha256'] = frames[4]['image_sha256']
        with self.assertRaisesRegex(ValueError, 'conflicting decoded'):
            assign_splits(frames, split_protocol())

    def test_frame_loss_reordering_and_bad_protocol_rejected(self):
        frames = self.frames()
        for invalid in (frames[1:], list(reversed(frames)), frames + [frames[0]]):
            with self.assertRaises(ValueError):
                assign_splits(invalid, split_protocol())
        for val, stride in ((5,30), (10,30), (3,0)):
            with self.assertRaises(ValueError):
                split_protocol('content-groups', val, stride)

    def test_diagnostic_pairs_stay_in_frozen_train_and_skip_same_rgb(self):
        frames = self.frames(100)
        self.duplicate(frames, [0,4,5,6,7,8])
        result, _ = assign_splits(frames, split_protocol('content-groups', 3, 30))
        pairs = diagnostic_pairs(result)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs, diagnostic_pairs(result))
        for a, b in pairs:
            self.assertEqual((a['split'], b['split']), ('train','train'))
            self.assertNotEqual(a['image_pixel_sha256'], b['image_pixel_sha256'])

    def test_public_frozen_re10k_ids_match_independent_rule(self):
        path = Path(__file__).resolve().parents[1]/'references/CV_Project/handoff/splits/re10k-1.json'
        if not path.exists():
            self.skipTest('Optional read-only public frozen split fixture is not installed')
        frozen = json.loads(path.read_text(encoding='utf-8'))
        # Published hashes establish equality classes only. Actual RGB hashing is
        # independently tested above and is mandatory during real preparation.
        frames = [dict(frame_id=f['original_index'], name=f['image_id']+'.png',
                       image_sha256=f['rgb_sha256'], image_pixel_sha256=f['rgb_sha256'])
                  for f in frozen['frames']]
        result, audit = assign_splits(frames, split_protocol('content-groups', 3, 30))
        self.assertEqual(audit['split_counts'], dict(train=186, val=46, test=47))
        self.assertEqual(audit['unique_content_count'], 177)
        self.assertEqual(audit['duplicate_group_count'], 102)
        for split in ('train','val','test'):
            self.assertEqual([Path(f['name']).stem for f in result if f['split']==split], frozen[split+'_ids'])


class FixedHoldoutTests(unittest.TestCase):
    frames = staticmethod(ContentSplitTests.frames)
    duplicate = staticmethod(ContentSplitTests.duplicate)

    def test_default_keeps_uniform_heldout_and_only_excludes_train_duplicates(self):
        frames = self.frames()
        self.duplicate(frames, [4, 5])
        self.duplicate(frames, [7, 8])
        self.duplicate(frames, [11, 12])  # Training-only duplicates stay in training.
        protocol = split_protocol()
        self.assertEqual(protocol['policy'], 'fixed-holdout')
        result, audit = assign_splits(frames, protocol)
        self.assertEqual([f['frame_id'] for f in result], list(range(31)))
        for split, residue in [('val', 8), ('test', 5)]:
            self.assertEqual([f['frame_id'] for f in result if f['split'] == split],
                             list(range(residue, 31, 10)))
        self.assertEqual([f['frame_id'] for f in result if f['split'] == 'excluded'], [4, 7])
        self.assertEqual([result[i]['split'] for i in [11, 12]], ['train', 'train'])
        self.assertEqual(result[4]['duplicate_of_heldout_names'], ['00005.png'])
        self.assertEqual(result[7]['exclusion_reason'], 'duplicate_of_heldout')
        self.assertEqual(audit['split_counts'], {'train': 23, 'val': 3, 'test': 3})
        self.assertEqual(audit['excluded_count'], 2)
        self.assertEqual(audit['cross_split_content_groups'], 0)
        group = next(g for g in audit['groups'] if '00004.png' in g['names'])
        self.assertEqual(group['active_splits'], ['test'])
        self.assertEqual(group['excluded_names'], ['00004.png'])
        self.assertNotIn('split', frames[0])

    def test_conflicting_heldout_or_sparse_inputs_fail_without_moving_ids(self):
        frames = self.frames()
        self.duplicate(frames, [5, 8])
        with self.assertRaisesRegex(ValueError, 'validation/test frames share content'):
            assign_splits(frames, split_protocol())
        frames = self.frames()
        self.duplicate(frames, [5, 30])
        with self.assertRaisesRegex(ValueError, 'Protected sparse input'):
            assign_splits(frames, split_protocol())
        with self.assertRaisesRegex(ValueError, 'sparse input was assigned to heldout'):
            assign_splits(self.frames(), split_protocol('fixed-holdout', 0, 30))

    def test_excluded_records_cannot_hide_arbitrary_or_active_leaked_content(self):
        import copy
        frames = self.frames()
        self.duplicate(frames, [4, 5])
        result, _ = assign_splits(frames, split_protocol())
        for field, value in [('exclusion_reason', 'other'), ('nominal_split', 'val'),
                             ('duplicate_of_heldout_names', ['00008.png']), ('sparse_input', True)]:
            invalid = copy.deepcopy(result); invalid[4][field] = value
            with self.assertRaisesRegex(ValueError, 'Invalid heldout-duplicate exclusion'):
                validate_split_isolation(invalid)
        invalid = copy.deepcopy(result); invalid[4]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'crosses split'):
            validate_split_isolation(invalid)
        invalid = copy.deepcopy(result); invalid[5]['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'Invalid heldout-duplicate exclusion'):
            validate_split_isolation(invalid)

    def test_re10k_original_uniform_ids_and_sparse_inputs_are_preserved(self):
        path = Path(__file__).resolve().parents[1]/'references/CV_Project/handoff/splits/re10k-1.json'
        if not path.exists():
            self.skipTest('Optional read-only public frozen split fixture is not installed')
        frozen = json.loads(path.read_text(encoding='utf-8'))
        # This verifies published equality groups and ID selection, not an
        # actual decode of server RGB. Preparation independently hashes pixels.
        frames = [dict(frame_id=f['original_index'], name=f['image_id']+'.png',
                       image_sha256=f['rgb_sha256'], image_pixel_sha256=f['rgb_sha256'])
                  for f in frozen['frames']]
        result, audit = assign_splits(frames, split_protocol())
        self.assertEqual(audit['split_counts'], {'train': 185, 'val': 28, 'test': 28})
        self.assertEqual(audit['excluded_count'], 38)
        self.assertEqual(audit['unique_content_counts_by_split'], {'train': 121, 'val': 28, 'test': 28})
        self.assertEqual(audit['unique_content_count'], 177)
        self.assertEqual(len(result), 279)
        self.assertEqual([f['frame_id'] for f in result], list(range(279)))
        for split, residue in [('val', 8), ('test', 5)]:
            self.assertEqual([f['frame_id'] for f in result if f['split'] == split],
                             list(range(residue, 279, 10)))
        self.assertTrue(all(result[i]['split'] == 'train' for i in range(0, 279, 30)))


class PreparationIntegrityTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        import p1_prepare
        self.prepare = p1_prepare
        self.tmp = project_tempdir()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.output = self.root/'course', self.root/'prepared'
        scene = self.source/'Re10k-1'; (scene/'images').mkdir(parents=True)
        records = []
        colors = list(range(12)); colors[3] = colors[2]; colors[5] = colors[4]
        for i, color in enumerate(colors):
            name = f'{i:05d}.png'
            Image.new('RGB', (256,256), (color,10,20)).save(scene/'images'/name)
            records.append(dict(image_name=name, fx=.8, fy=.8, cx=.5, cy=.5,
                                cam_quat=[0,0,0,1], cam_trans=[i*.01,0,0]))
        (scene/'cameras.json').write_text(json.dumps(records))
        (scene/'intrinsics.json').write_text('{}')
        self.scene_patch = patch.dict(p1_prepare.SCENES, {'re10k-1': ('Re10k-1','images',12)})
        self.scene_patch.start(); self.addCleanup(self.scene_patch.stop)
        # Rendering/SIFT are separate unchanged geometry diagnostics. Everything
        # involving source images, hashes, partitions and output files runs here.
        self.diagnostic_patch = patch.object(p1_prepare, 'diagnose', return_value={'warnings': []})
        self.diagnostic_patch.start(); self.addCleanup(self.diagnostic_patch.stop)

    def run_prepare(self, **options):
        return self.prepare.prepare_scene('re10k-1', self.source, self.output,
                                          val_mod10=options.pop('val_mod10', 3),
                                          split_policy=options.pop('split_policy', 'content-groups'), **options)

    def test_fixed_holdout_real_prepare_excludes_only_training_duplicate_and_reenters(self):
        # Exercise the real default, without replacing hashing, assignment, file
        # writes or link construction. Visual diagnostics alone are mocked.
        summary = self.prepare.prepare_scene('re10k-1', self.source, self.output)
        manifest = Path(summary['scene_json'])
        original = manifest.read_bytes(); original_mtime = manifest.stat().st_mtime_ns
        data = json.loads(original)
        self.assertEqual(data['split_protocol']['policy'], 'fixed-holdout')
        self.assertEqual(data['split_counts'], {'train': 9, 'val': 1, 'test': 1})
        self.assertEqual(data['excluded_count'], 1)
        self.assertEqual(len(data['frames']), 12)
        self.assertEqual(data['frames'][4]['split'], 'excluded')
        self.assertEqual(data['frames'][5]['split'], 'test')
        self.assertEqual(data['frames'][8]['split'], 'val')
        self.assertEqual(data['frames'][4]['duplicate_of_heldout_names'], ['00005.png'])
        self.assertTrue((manifest.parent/'images/00004.png').is_file())
        self.assertFalse((manifest.parent/'train/images/00004.png').exists())
        self.assertEqual((manifest.parent/'excluded.txt').read_text(), '00004.png\n')
        excluded = json.loads((manifest.parent/'excluded.json').read_text())
        self.assertEqual(excluded[0]['name'], '00004.png')
        self.assertEqual(len(list((manifest.parent/'train/images').iterdir())), 9)
        self.prepare.prepare_scene('re10k-1', self.source, self.output)
        self.assertEqual(manifest.read_bytes(), original)
        self.assertEqual(manifest.stat().st_mtime_ns, original_mtime)
        with self.assertRaisesRegex(ValueError, 'split protocol'):
            self.run_prepare(val_mod10=8)
        self.assertEqual(manifest.read_bytes(), original)

    def test_real_prepare_locks_partitions_and_train_inputs(self):
        summary = self.run_prepare()
        manifest = Path(summary['scene_json'])
        original = manifest.read_bytes(); original_mtime = manifest.stat().st_mtime_ns
        data = json.loads(original)
        self.assertEqual(data['split_counts'], {'train':8,'val':2,'test':2})
        self.assertEqual(data['content_group_audit']['cross_split_content_groups'], 0)
        self.assertEqual({p.name for p in (manifest.parent/'train/images').iterdir()},
                         {f['name'] for f in data['frames'] if f['split']=='train'})
        for frame in data['frames']:
            self.assertEqual(frame['source_sha256'], frame['image_sha256'])
            self.assertEqual(frame['source_pixel_sha256'], frame['image_pixel_sha256'])
        self.run_prepare()
        self.assertEqual(manifest.read_bytes(), original)
        self.assertEqual(manifest.stat().st_mtime_ns, original_mtime)
        with self.assertRaisesRegex(ValueError, 'split protocol'):
            self.run_prepare(val_mod10=8)
        self.assertEqual(manifest.read_bytes(), original)

    def test_changed_image_and_heldout_training_copy_rejected(self):
        from PIL import Image
        summary = self.run_prepare(); manifest = Path(summary['scene_json'])
        original = manifest.read_bytes()
        leaked = manifest.parent/'train/images/00005.png'
        leaked.write_bytes((manifest.parent/'images/00005.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'outside the frozen train'):
            self.run_prepare()
        leaked.unlink()
        Image.new('RGB',(256,256),(255,0,0)).save(manifest.parent/'images/00002.png')
        with self.assertRaisesRegex(ValueError, 'Existing prepared data/source changed'):
            self.run_prepare()
        self.assertEqual(manifest.read_bytes(), original)

    def test_legacy_manifest_never_overwritten(self):
        out = self.output/'re10k-1'; out.mkdir(parents=True)
        path = out/'scene.json'; original = '{"schema_version":1}'
        path.write_text(original)
        with self.assertRaisesRegex(ValueError, 'different/legacy split protocol'):
            self.run_prepare()
        self.assertEqual(path.read_text(), original)
        self.assertEqual(set(p.name for p in out.iterdir()), {'scene.json'})


if __name__=='__main__':unittest.main()
