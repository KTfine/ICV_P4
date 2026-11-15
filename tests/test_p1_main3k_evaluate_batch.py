import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import p1_main3k_evaluate_batch as batch


class Main3kEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'configs/part1-main3k-v1.json').read_text(encoding='utf-8'))

    def test_two_shards_cover_same_twelve_sources_without_overlap(self):
        left=batch.plan(self.config,0,2);right=batch.plan(self.config,1,2)
        self.assertEqual(len(left),6);self.assertEqual(len(right),6)
        self.assertEqual({j['pair_index'] for j in left+right},set(range(12)))
        self.assertTrue(all('part1-runtime15-v1' in j['model'] for j in left+right))

    def test_mixing_independent_dense_runs_is_rejected(self):
        c=copy.deepcopy(self.config);c['model_root']='outputs/part1-early3k-v1'
        with self.assertRaises(ValueError):batch.plan(c,0,1)

    def test_test_step_coverage_and_mean_must_match(self):
        frames=[{'name':'a','split':'train'},{'name':'b','split':'test'}]
        m={'scene':'re10k-1','method':'vggt','iteration':3000,'split':'test','view_count':1,
           'psnr':11.,'ssim':.3,'lpips_vgg':.5,'per_view':[{'name':'b','psnr':11.,'ssim':.3,'lpips_vgg':.5}]}
        self.assertEqual(batch.check_metrics(m,frames,'re10k-1','vggt'),['b'])
        for field,value in [('iteration',15000),('psnr',20.),('method','da3')]:
            changed=copy.deepcopy(m);changed[field]=value
            with self.assertRaises(ValueError):batch.check_metrics(changed,frames,'re10k-1','vggt')


if __name__=='__main__':unittest.main()
