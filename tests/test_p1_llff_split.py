"""CPU checks for the frozen LLFF holdout and unchanged course protocols."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from p1_split import assign_splits, llff_split_protocol, split_protocol


def frames(count):
    return [{'name': f'{i:05}.png', 'frame_id': i,
             'image_sha256': hashlib.sha256(f'file:{i}'.encode()).hexdigest(),
             'image_pixel_sha256': hashlib.sha256(f'pixels:{i}'.encode()).hexdigest()}
            for i in range(count)]


class LLFFHoldoutTests(unittest.TestCase):
    def test_standard_test_anchors_and_no_validation_or_sparse_inputs(self):
        source = frames(17)
        original = copy.deepcopy(source)
        assigned, audit = assign_splits(source, llff_split_protocol())
        self.assertEqual([f['name'] for f in assigned if f['split'] == 'test'],
                         ['00000.png', '00008.png', '00016.png'])
        self.assertEqual(audit['split_counts'], {'train': 14, 'val': 0, 'test': 3})
        self.assertEqual(audit['nominal_split_counts'], {'test': 3, 'train': 14})
        self.assertTrue(all(f['sparse_input'] is False for f in assigned))
        self.assertEqual(audit['excluded_count'], 0)
        self.assertEqual(audit['reassignments'], [])
        self.assertEqual(source, original)

    def test_filename_order_is_lexicographic_not_numeric_or_colmap_id_order(self):
        source = frames(3)
        for frame, name in zip(source, ['image1.png', 'image2.png', 'image10.png']):
            frame['name'] = name
        with self.assertRaisesRegex(ValueError, 'lexicographically sorted'):
            assign_splits(source, split_protocol('llff-holdout'))
        source.sort(key=lambda frame: frame['name'])
        for rank, frame in enumerate(source):
            frame['frame_id'] = rank
        assigned, _ = assign_splits(source, split_protocol('llff-holdout'))
        self.assertEqual([f['name'] for f in assigned],
                         ['image1.png', 'image10.png', 'image2.png'])

    def test_missing_original_rank_is_not_silently_renumbered(self):
        source = frames(17)
        del source[7]
        with self.assertRaisesRegex(ValueError, 'original ranks'):
            assign_splits(source, split_protocol('llff-holdout'))

    def test_cross_split_duplicate_pixels_are_rejected_without_moving_test(self):
        source = frames(17)
        source[1]['image_pixel_sha256'] = source[0]['image_pixel_sha256']
        original = copy.deepcopy(source)
        with self.assertRaisesRegex(ValueError, 'Content crosses split boundaries'):
            assign_splits(source, split_protocol('llff-holdout'))
        self.assertEqual(source, original)

    def test_within_training_duplicates_are_retained_and_audited(self):
        source = frames(17)
        source[2]['image_pixel_sha256'] = source[1]['image_pixel_sha256']
        assigned, audit = assign_splits(source, split_protocol('llff-holdout'))
        self.assertEqual(len(assigned), 17)
        self.assertEqual(audit['split_counts'], {'train': 14, 'val': 0, 'test': 3})
        self.assertEqual(audit['unique_content_count'], 16)
        self.assertEqual(audit['duplicate_group_count'], 1)
        self.assertEqual(audit['encoding_variant_group_count'], 1)
        self.assertEqual(audit['unique_content_counts_by_split'], {'test': 3, 'train': 13})
        group = next(g for g in audit['groups'] if len(g['names']) == 2)
        self.assertEqual(group['names'], ['00001.png', '00002.png'])
        self.assertFalse(group['contains_sparse_input'])

    def test_modified_protocol_is_rejected(self):
        for change in ({'test_stride': 4}, {'test_offset': 1}, {'validation': 'every16'},
                       {'val_mod10': 8}, {'version': True}, {'test_offset': False}):
            protocol = {**split_protocol('llff-holdout'), **change}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'split protocol'):
                assign_splits(frames(17), protocol)
        protocol = split_protocol('llff-holdout')
        del protocol['validation']
        with self.assertRaisesRegex(ValueError, 'split protocol'):
            assign_splits(frames(17), protocol)
        with self.assertRaisesRegex(ValueError, 'no validation'):
            split_protocol('llff-holdout', val_mod10=3)

    def test_course_protocol_outputs_match_prechange_snapshots(self):
        # Complete canonical protocol/frame/audit snapshots captured before LLFF
        # support, including exclusion, group reassignment and within-train duplicates.
        snapshots = {
            'fixed-holdout': 'c319882e931480d026ec39bd7f6420400dfc01c65b94c9b4a420c831a2b0649b',
            'content-groups': '379836e9fac3c9397f4f4b6a6085b407fb20ed67b61f87e483ae80b54ac9cf73',
            'legacy': 'b160cbadad538a9dee3f9605fcf1c9d0870809d2170f40d7f0879b918e956f42',
        }
        for policy, expected in snapshots.items():
            source = frames(40)
            if policy in ('fixed-holdout', 'content-groups'):
                source[7]['image_pixel_sha256'] = source[5]['image_pixel_sha256']
            if policy == 'content-groups':
                source[8]['image_pixel_sha256'] = source[0]['image_pixel_sha256']
            if policy == 'legacy':
                source[3]['image_pixel_sha256'] = source[2]['image_pixel_sha256']
            protocol = split_protocol(policy)
            assigned, audit = assign_splits(source, protocol)
            serialized = json.dumps({'protocol': protocol, 'frames': assigned, 'audit': audit},
                                    sort_keys=True, separators=(',', ':')).encode()
            with self.subTest(policy=policy):
                self.assertEqual(hashlib.sha256(serialized).hexdigest(), expected)


if __name__ == '__main__':
    unittest.main()
