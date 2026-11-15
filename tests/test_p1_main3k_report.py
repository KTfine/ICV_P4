import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import p1_main3k_report as report
import test_p1_budget15_report as fixture_module


class Main3kReportTests(unittest.TestCase):
    def setUp(self):
        fixture=fixture_module.ReportTests('runTest');fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.root,self.write,self.fixture=fixture.root,fixture.write,fixture

    def prepared(self):
        config,scene,model=self.fixture.make_main_fixture()
        config['scenes']=[scene]
        old,_=report.base.load_main(self.root,config,scene,'vggt')
        metric=report.base.read(model/'evaluation/test_15000/metrics.json')
        metric['iteration']=3000;metric['psnr']=22.
        for view in metric['per_view']:view['psnr']=22.
        self.write(model.relative_to(self.root)/'evaluation/test_3000/metrics.json',metric)
        time={'iteration':3000,'gs_seconds_at_save':4.01,'model_save_seconds':.2,'gs_plus_model_save_seconds':4.21,
              'time_position':"Saved model is the validation state before this iteration's optimizer/densification"}
        self.write(model.relative_to(self.root)/'checkpoint_runtime.json',{'3000':time})
        runtime=report.base.read(model/'runtime.json');runtime['checkpoint_timings']={'3000':time}
        self.write(model.relative_to(self.root)/'runtime.json',runtime)
        return config,scene,model,old

    def test_prefix_report_uses_actual_checkpoint_time_and_matched15k_test(self):
        config,scene,model,old=self.prepared()
        row=report.load_main(self.root,config,config,scene,'vggt',old)
        self.assertEqual(row['iterations'],3000)
        self.assertEqual(row['gs_seconds'],4.01)  # Not validation time4, full training20, or20/5.
        self.assertEqual(row['final_save_seconds'],.2)
        self.assertAlmostEqual(row['total_seconds'],8.81)
        self.assertEqual(row['test_psnr'],22)
        self.assertEqual(row['late_test_psnr'],21)

    def test_dense_early_source_cannot_replace_one_main_pair(self):
        config,scene,model,old=self.prepared()
        old['source_paths']['model']='outputs/part1-early3k-v1/re10k-1/vggt/repeat_00'
        with self.assertRaisesRegex(ValueError,'cannot mix'):
            report.load_main(self.root,config,config,scene,'vggt',old)

    def test_checkpoint_export_time_cannot_be_changed_or_double_counted(self):
        config,scene,model,old=self.prepared()
        runtime=report.base.read(model/'runtime.json')
        runtime['checkpoint_timings']['3000']['gs_seconds_at_save']=5.
        with self.assertRaisesRegex(ValueError,'differs from'):
            report.checkpoint_time(model,runtime)
        time=report.base.read(model/'checkpoint_runtime.json')
        time['3000']['gs_plus_model_save_seconds']=8.
        self.write(model.relative_to(self.root)/'checkpoint_runtime.json',time)
        runtime['checkpoint_timings']=time
        with self.assertRaisesRegex(ValueError,'compute plus save'):
            report.checkpoint_time(model,runtime)

    def test_changed3k_alignment_or_metric_mean_blocks_publication(self):
        config,scene,model,old=self.prepared()
        path=model.relative_to(self.root)/'evaluation/test_3000/metrics.json'
        metric=report.base.read(self.root/path)
        metric['pose_alignment']['scale']=2.
        self.write(path,metric)
        with self.assertRaisesRegex(ValueError,'alignment changed'):
            report.load_main(self.root,config,config,scene,'vggt',old)
        metric['pose_alignment']['scale']=1.;metric['psnr']=23.
        self.write(path,metric)
        with self.assertRaisesRegex(ValueError,'Evaluation mean'):
            report.load_main(self.root,config,config,scene,'vggt',old)

    def diagnostic(self):
        context={'kind':'camera-depth-oracle','variant':'ref-k-pred-pose',
                 'reference_usage':{'training_K':True,'training_pose':False,'heldout_fit_or_optimization':False},
                 'evaluation_alignment_policy':'normal_train_fit','cameras_extent_policy':'normal',
                 'baseline_initialization':report.DIAG_INIT['pred-k-pred-pose'],
                 'baseline_model':report.DIAG_BASELINE['pred-k-pred-pose']}
        control={'optimization':{'iterations':3000},'pipeline':{},'seed':42,
                 'validation_iterations':[1000,3000],'model':{'sh_degree':3,'source_path':'a','model_path':'x'}}
        ref=copy.deepcopy(control);ref['initialization_context']=context;ref['model']['source_path']='b'
        return control,ref,context

    def test_reference_k_keeps_matched_control_and_normal_per_arm_mapping(self):
        control,ref,context=self.diagnostic()
        options={'control_init':self.root/report.DIAG_INIT['pred-k-pred-pose'],'context':context,'root':self.root}
        report.verify_diagnostic_pair(control,ref,**options)
        context['baseline_initialization']='initialization/part1-runtime15-v1/re10k-1/vggt/repeat_00'
        with self.assertRaisesRegex(ValueError,'original matched'):
            report.verify_diagnostic_pair(control,ref,**options)
        context['baseline_initialization']=report.DIAG_INIT['pred-k-pred-pose']
        context['evaluation_alignment_policy']='frozen_baseline'
        with self.assertRaisesRegex(ValueError,'coherent original'):
            report.verify_diagnostic_pair(control,ref,**options)

    def test_reference_k_rejects_changed_optimizer_and_hidden_reference_pose(self):
        control,ref,context=self.diagnostic()
        options={'control_init':self.root/report.DIAG_INIT['pred-k-pred-pose'],'context':context,'root':self.root}
        ref['optimization']['iterations']=15000
        with self.assertRaisesRegex(ValueError,'different training recipes'):
            report.verify_diagnostic_pair(control,ref,**options)
        ref['optimization']['iterations']=3000;context['reference_usage']['training_pose']=True
        with self.assertRaisesRegex(ValueError,'coherent original'):
            report.verify_diagnostic_pair(control,ref,**options)

    def test_paired_budget_record_must_be_complete_and_bound_to_saved_protocol(self):
        condition='pred-k-pred-pose'; model=self.root/report.DIAG_ROOT/condition
        self.write(model.relative_to(self.root)/'training_protocol.json',{'seed':42})
        original_pair={}
        for arm,path in report.DIAG_BASELINE.items():
            protocol={'manifest_sha256':'manifest','cameras_sha256':arm,'points_sha256':arm}
            self.write(Path(path)/'training_protocol.json',protocol)
            original_pair[arm]={'original_protocol_sha256':report.base.digest(self.root/path/'training_protocol.json'),**protocol}
        sources={'adapter':'scripts/p1_referencek3k_train.py','trainer':'scripts/p1_train.py',
                 'train_support':'scripts/p1_train_support.py','upstream_train':'external/gaussian-splatting/train.py'}
        for path in sources.values():self.write(path,{'source':path})
        self.write('configs/part1-referencek3k-v1.json',{'iterations':3000})
        record={'status':'complete','condition':condition,'iterations':3000,'validation_iterations':[1000,3000],
                'seed':42,'original_pair':original_pair,
                'training_protocol_sha256':report.base.digest(model/'training_protocol.json'),
                'allowed_changes':['optimization.iterations','resolved_training_configuration.iterations',
                                   'resolved_training_configuration.validation_iterations'],
                'source_sha256':{key:report.base.digest(self.root/path) for key,path in sources.items()},
                'config_sha256':report.base.digest(self.root/'configs/part1-referencek3k-v1.json')}
        path=model.relative_to(self.root)/'paired_budget_protocol.json';self.write(path,record)
        report.checked_diagnostic_record(self.root,model,condition)
        record['status']='running';self.write(path,record)
        with self.assertRaisesRegex(ValueError,'Incomplete'):report.checked_diagnostic_record(self.root,model,condition)
        record['status']='complete';self.write(path,record)
        self.write(model.relative_to(self.root)/'training_protocol.json',{'seed':43})
        with self.assertRaisesRegex(ValueError,'changed after completion'):
            report.checked_diagnostic_record(self.root,model,condition)

    def test_budget_deltas_use_fixed_states_not_validation_selected_scores(self):
        r={'scene':'s','method':'m','gs_seconds':2.,'late_gs_seconds':15.,
           'test_psnr':21.,'test_ssim':.8,'test_lpips_vgg':.2,
           'late_test_psnr':20.,'late_test_ssim':.81,'late_test_lpips_vgg':.18,
           'best_test_psnr':99.}
        got=report.comparisons([r])[0]
        self.assertEqual(got['psnr_15k_minus_3k'],-1.)
        self.assertAlmostEqual(got['lpips_relative_reduction_15k_percent'],10.)
        self.assertEqual(got['training_time_ratio_15k_over_3k'],7.5)


if __name__=='__main__':unittest.main()
