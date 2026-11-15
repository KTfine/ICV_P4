import importlib.util
from pathlib import Path
import unittest


spec=importlib.util.spec_from_file_location('study',Path(__file__).resolve().parents[1]/'scripts/p1_early3k_study_report.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


def fixture():
    runs=[];validation=[]
    for scene in study.SCENES:
        for method in study.METHODS:
            stopped=scene=='re10k-1' and method in ('vggt','da3')
            steps=study.STEPS[:6 if method=='vggt' else 7] if stopped else study.STEPS
            validation.extend({'scene':scene,'method':method,'iteration':step,'psnr':10+i,
                               'checkpoint_saved':True} for i,step in enumerate(steps))
            runs.append({'scene':scene,'method':method,'status':'stopped' if stopped else 'complete',
                         'fixed3k_test':None if stopped else {'psnr':20.,'ssim':.6,'lpips_vgg':.3},
                         'fixed15k_test':{'psnr':19.,'ssim':.7,'lpips_vgg':.2},
                         'validation_selected_test':None if stopped else {'psnr':200.,'ssim':.9,'lpips_vgg':.01},
                         'selected_iteration':None if stopped else 3000,
                         'runtime3k':None if stopped else {'initialization_seconds':5.,'gs_seconds':10.,'final_save_seconds':1.,'total_seconds':16.}})
    return {'observation_steps':list(study.STEPS),'runs':runs,'validation':validation}


class StudyReportTests(unittest.TestCase):
    def test_stopped_groups_cannot_enter_complete_budget_comparison(self):
        data=fixture();study.validate(data)
        self.assertEqual(len(study.comparisons(data)),10)
        stopped=next(r for r in data['runs'] if r['status']=='stopped')
        stopped['fixed3k_test']={'psnr':30.,'ssim':.9,'lpips_vgg':.1}
        with self.assertRaisesRegex(ValueError,'Stopped run'):
            study.validate(data)

    def test_comparison_uses_fixed_budget_and_correct_lpips_direction(self):
        data=fixture();rows=study.comparisons(data);counts=study.counts(data)
        self.assertEqual(rows[0]['fixed3k_minus_15k_psnr'],1.)
        self.assertEqual(rows[0]['selected_psnr'],200.)
        self.assertEqual(counts['fixed3k_better_than_15k'],{'psnr':10,'ssim':0,'lpips_vgg':0})
        self.assertEqual(counts['observed_nodes'],213)

    def test_missing_save_and_test_driven_selection_are_rejected(self):
        data=fixture();data['validation'][0]['checkpoint_saved']=False
        with self.assertRaisesRegex(ValueError,'Complete run missing'):
            study.validate(data)
        data=fixture();data['runs'][0]['selected_iteration']=100
        with self.assertRaisesRegex(ValueError,'validation selection'):
            study.validate(data)


if __name__=='__main__':unittest.main()
