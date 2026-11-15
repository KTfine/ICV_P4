import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import p1_budget15_report as report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def test_metric_mean_and_coverage_are_verified(self):
        manifest = {'scene':'x', 'frames':[{'name':'a','split':'test'}, {'name':'b','split':'test'}]}
        metric = {'scene':'x','method':'vggt','split':'test','iteration':15000,'view_count':2,
                  'per_view':[{'name':'a','psnr':20.,'ssim':.8,'lpips_vgg':.2},
                              {'name':'b','psnr':22.,'ssim':.9,'lpips_vgg':.1}],
                  'psnr':21.,'ssim':.85,'lpips_vgg':.15}
        path = self.write('metric.json', metric)
        self.assertEqual(report.checked_metrics(path, manifest, 'vggt', 15000)['psnr'],21.)
        metric['psnr'] = 22
        self.write('metric.json', metric)
        with self.assertRaisesRegex(ValueError,'Evaluation mean'):
            report.checked_metrics(path, manifest,'vggt',15000)
        metric['psnr'] = 21
        metric['per_view'].reverse()
        self.write('metric.json', metric)
        with self.assertRaisesRegex(ValueError,'coverage'):
            report.checked_metrics(path,manifest,'vggt',15000)

    def test_selection_uses_validation_only_and_earliest_tie(self):
        rows=[{'iteration':step,'psnr':20.,'test_psnr':100 if step==15000 else 1} for step in report.STEPS]
        self.assertEqual(report.sampled_best(rows)['iteration'],1000)
        rows[3]['psnr']=21
        self.assertEqual(report.sampled_best(rows)['iteration'],7000)
        with self.assertRaises(ValueError): report.sampled_best(rows[:-1])

    def test_time_accounting_rejects_missing_or_double_counted_time(self):
        r={'wall':10,'core':7,'save':2,'diagnostic':1,'residual':0}
        report.accounting(r,'wall',['core','save','diagnostic'],'residual')
        r['core']=8
        with self.assertRaises(ValueError): report.accounting(r,'wall',['core','save','diagnostic'],'residual')
        with self.assertRaises(ValueError): report.nonnegative({'x':float('nan')},'x')
        with self.assertRaises(ValueError): report.nonnegative({'x':True},'x')

    def test_source_paths_cannot_escape_project(self):
        with self.assertRaises(ValueError): report.within(self.root,'../outside')
        self.assertEqual(report.within(self.root,'valid/file.json'),self.root/'valid/file.json')

    def test_camera_errors_remove_global_gauge_and_compare_normalized_focal_lengths(self):
        np=report.np
        rotation=np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        translation=np.asarray([1.,2.,3.]); scale=2.
        centers=np.asarray([[-1.,0.,0.],[0.,1.,0.],[1.,0.,0.]])
        frames=[]; cameras=[]
        for i,center in enumerate(centers):
            ref=np.eye(4); ref[:3,3]=center
            pred=np.eye(4); pred[:3,:3]=rotation.T
            pred[:3,3]=rotation.T@(center-translation)/scale
            frames.append({'name':str(i),'split':'train','width':200,'height':100,
                           'K_ref':[[100.,0.,100.],[0.,50.,50.],[0.,0.,1.]],'c2w_ref':ref.tolist()})
            # Half-resolution calibration plus 10% fx error; fy is exact.
            cameras.append({'name':str(i),'width':100,'height':50,
                            'K':[[55.,0.,50.],[0.,25.,25.],[0.,0.,1.]],'c2w':pred.tolist()})
        alignment={'fit_names':[str(i) for i in range(3)],'scale':scale,'rotation':rotation.tolist(),
                   'translation':translation.tolist(),'ate_rmse_over_reference_rms_radius':0.,'rotation_mean_deg':0.}
        actual=report.camera_errors(cameras,frames,alignment)
        self.assertAlmostEqual(actual['nate_percent'],0.)
        self.assertAlmostEqual(actual['rotation_mean_deg'],0.)
        self.assertAlmostEqual(actual['focal_mean_absolute_relative_error_percent'],5.)
        angle=np.deg2rad(12.)
        residual=np.asarray([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
        for camera in cameras:
            pose=np.asarray(camera['c2w'])
            pose[:3,:3]=rotation.T@residual
            pose[:3,3]+=rotation.T@np.asarray([0.,0.,.3])/scale
            camera['c2w']=pose.tolist()
        radius=np.sqrt(np.mean(np.sum((centers-centers.mean(0))**2,axis=1)))
        alignment['ate_rmse_over_reference_rms_radius']=.3/radius
        alignment['rotation_mean_deg']=12.
        actual=report.camera_errors(cameras,frames,alignment)
        self.assertAlmostEqual(actual['nate_percent'],100*.3/radius)
        self.assertAlmostEqual(actual['rotation_mean_deg'],12.)

    def timing_fixture(self, names):
        runtime={'init_seconds':5.,'excluded_diagnostic_seconds':.2,'initialization_wall_seconds':5.2,
                 'accounting_residual_seconds':0.,'excluded_breakdown_seconds':{'adapter_metadata_io':.05,
                    'export_equivalence_audit':.1,'structural_validation':.05},
                 'script_sha256':{name:sorted(values)[0] for name,values in report.INPUT_PLAN_AUDITED_SOURCES.items()}}
        status={'config':{'vggt_reference':'first','vggt_deduplicate_exact_rgb':False},
                'timing_seconds':{'inference_input_plan':.4},'input_names':names,
                'vggt_inference':{'reference_policy':'first','reference_original_index':0,'reference_name':names[0],
                    'deduplication':'disabled','num_original_training_frames':len(names),'num_inference_images':len(names),
                    'inference_input_names':names,'inference_to_original_index':list(range(len(names))),
                    'original_to_inference_index':list(range(len(names)))}}
        return runtime,status

    def test_measured_cpu_input_audit_is_deducted_only_from_vggt(self):
        runtime,status=self.timing_fixture(['a','b'])
        result=report.clean_initialization_time(runtime,status,'vggt',['a','b'])
        self.assertAlmostEqual(result['initialization_seconds'],4.6)
        self.assertEqual(result['initialization_raw_seconds'],5.)
        self.assertAlmostEqual(result['initialization_excluded_diagnostics_seconds'],.6)
        self.assertEqual(runtime['init_seconds'],5.)  # Source is unchanged.
        for method in ('colmap','omega','da3'):
            other=report.clean_initialization_time(runtime,{},method,[])
            self.assertEqual(other['initialization_seconds'],5.)
            self.assertEqual(other['initialization_input_plan_excluded_seconds'],0.)

    def test_input_audit_correction_rejects_reordered_or_deduplicated_inputs(self):
        for key,value in [('deduplication','exact_decoded_rgb'),('inference_to_original_index',[1,0]),
                          ('original_to_inference_index',[1,0]),('num_inference_images',1)]:
            runtime,status=self.timing_fixture(['a','b']); status['vggt_inference'][key]=value
            with self.assertRaisesRegex(ValueError,'identity order'):
                report.clean_initialization_time(runtime,status,'vggt',['a','b'])

    def test_input_audit_correction_rejects_unknown_code_or_double_subtraction(self):
        runtime,status=self.timing_fixture(['a','b'])
        runtime['script_sha256']['p1_runtime_initialize.py']='different'
        with self.assertRaisesRegex(ValueError,'audited initializer'):
            report.clean_initialization_time(runtime,status,'vggt',['a','b'])
        runtime,status=self.timing_fixture(['a','b'])
        runtime['excluded_breakdown_seconds']['inference_input_plan']=.4
        with self.assertRaisesRegex(ValueError,'double subtraction'):
            report.clean_initialization_time(runtime,status,'vggt',['a','b'])

    def test_input_audit_duration_must_be_finite_nonnegative_and_within_core(self):
        for value in (-1,5,6,float('nan'),True):
            runtime,status=self.timing_fixture(['a','b']); status['timing_seconds']['inference_input_plan']=value
            with self.assertRaises(ValueError): report.clean_initialization_time(runtime,status,'vggt',['a','b'])

    def test_audited_portable_adapter_hashes_are_accepted(self):
        for source_hash in ('48076a0ebb20c02643d039c9362ca43b65886d83ae2ffa0128767dbb065f7470',
                            'e1d20cebca2eda307224fddd44e5a0db7de9182cf3f522b9105ea4b9ec8f6da5'):
            runtime,status=self.timing_fixture(['a','b'])
            runtime['script_sha256']['p1_initialize.py']=source_hash
            self.assertAlmostEqual(report.clean_initialization_time(runtime,status,'vggt',['a','b'])['initialization_seconds'],4.6)

    def test_main_only_does_not_read_missing_supplementary_models(self):
        config={'scenes':[{'scene':name} for name in report.SCENES], 'methods':list(report.METHODS),
                'reuse_evaluations':[]}
        self.write('config.json',config)
        def load_mock(root, config, scene, method):
            return ({'scene':scene['scene'],'method':method,'test_psnr':20.,'best_validation_iteration':15000},
                    [{'scene':scene['scene'],'method':method,'iteration':s} for s in report.STEPS])
        with patch.object(report,'load_main',side_effect=load_mock) as main_loader, \
                patch.object(report,'load_supplements',side_effect=AssertionError('Should not load old models')):
            bundle=report.collect(self.root,'config.json',main_only=True)
            self.assertEqual(main_loader.call_count,12)
        self.assertEqual(bundle['scope'],'main-only')
        self.assertEqual(bundle['source_audit']['main_checkpoints'],96)
        self.assertEqual(bundle['source_audit']['reused_mip_models'],0)
        self.assertEqual(bundle['source_audit']['reused_diagnostic_models'],0)
        self.assertEqual(len(bundle['scaling_comparison']),3)
        out=self.root/'report'
        with patch.object(report,'charts'),patch.object(report,'render_plate',return_value=[]) as plate, \
                patch.object(report,'stage_plate',return_value={}):
            report.publish(self.root,bundle,out)
            self.assertEqual(plate.call_count,3)
        self.assertTrue((out/'main_summary.csv').exists())
        self.assertFalse((out/'mip360_summary.csv').exists())
        self.assertFalse((out/'reference_k_summary.csv').exists())
        with patch.object(report,'load_main',side_effect=load_mock):
            with self.assertRaisesRegex(ValueError,'use --main-only'):
                report.collect(self.root,'config.json')
        with patch.object(report,'load_main',side_effect=ValueError('Incomplete formal source')):
            with self.assertRaisesRegex(ValueError,'Incomplete formal source'):
                report.collect(self.root,'config.json',main_only=True)

    def make_main_fixture(self):
        identity=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        K=[[10.,0.,5.],[0.,10.,5.],[0.,0.,1.]]
        frames=[]; cameras=[]
        for i in range(7):
            pose=copy.deepcopy(identity); pose[0][3]=i-1
            split='train' if i<3 else 'val' if i<5 else 'test'
            f={'name':f'{i}.png','split':split,'width':10,'height':10,'K_ref':K,'c2w_ref':pose}
            frames.append(f)
            if split=='train': cameras.append({'name':f['name'],'width':10,'height':10,'K':K,'c2w':pose})
        scene={'scene':'re10k-1','manifest':'data/scene.json','baseline_protocols':{'vggt':'old/protocol.json'}}
        config={'initialization_root':'initialization/part1-runtime15-v1','model_root':'outputs/part1-runtime15-v1'}
        init=Path(config['initialization_root'])/'re10k-1/vggt/repeat_00'
        model=Path(config['model_root'])/'re10k-1/vggt/repeat_00'
        manifest={'scene':'re10k-1','frames':frames}
        mpath=self.write(scene['manifest'],manifest)
        cpath=self.write(init/'cameras.json',{'scene':'re10k-1','method':'vggt','cameras':cameras})
        ppath=self.write(init/'points.ply',{'fixture':True})
        init_runtime,init_status=self.timing_fixture([f['name'] for f in frames if f['split']=='train'])
        self.write(init/'status.json',{**init_status,'status':'complete','num_initial_points':3})
        self.write(init/'runtime.json',{**init_runtime,'status':'complete','scene':'re10k-1','method':'vggt',
            'manifest_sha256':report.digest(mpath),'init_seconds':5.,'excluded_diagnostic_seconds':.2,
            'initialization_wall_seconds':5.2,'accounting_residual_seconds':0,
            'output_sha256':{'points.ply':report.digest(ppath)}})
        old={'seed':42,'camera_optimization':False,'exposure_optimization':False,
             'optimization':{'iterations':30000,'position_lr_max_steps':30000,'densify_until_iter':15000},
             'pipeline':{},'model':{'source_path':'unused','model_path':'unused','resolution':1}}
        self.write('old/protocol.json',old)
        protocol={**copy.deepcopy(old),'manifest':str(mpath),'initialization':str(self.root/init),
            'manifest_sha256':report.digest(mpath),'cameras_sha256':report.digest(cpath),'points_sha256':report.digest(ppath),
            'validation_iterations':list(report.STEPS),'checkpoint':None}
        protocol['optimization']['iterations']=15000
        protocol_path=self.write(model/'training_protocol.json',protocol)
        self.write(model/'training_status.json',{'status':'complete','iteration':15000})
        self.write(model/'runtime.json',{'status':'complete','gs_seconds':20.,'intermediate_save_seconds':3.,
            'final_save_seconds':1.,'excluded_diagnostics_seconds':2.,'loop_wall_seconds':26.,'accounting_error_seconds':0.,
            'protocol_sha256':report.digest(protocol_path),'gpu_uuid':'GPU-fixture','gpu_name':'fixture'})
        for i,step in enumerate(report.STEPS):
            psnr=25. if step==7000 else 20.
            preview=[]
            for name in ('3','4'):
                rend=f'validation/iteration_{step}/{name}_render.png'; target=rend.replace('_render','_target')
                self.write(model/rend,{}); self.write(model/target,{})
                preview.append({'name':name+'.png','render':rend,'target':target})
            self.write(model/f'validation/iteration_{step}.json',{'iteration':step,'split':'val',
                'views':[{'name':'3.png','psnr':psnr,'ssim':.8},{'name':'4.png','psnr':psnr,'ssim':.8}],
                'psnr':psnr,'ssim':.8,'gs_seconds':2.*(i+1),'gaussian_count':3,'preview_images':preview})
            self.write(model/f'point_cloud/iteration_{step}/metadata.json',{'iteration':step})
            self.write(model/f'point_cloud/iteration_{step}/point_cloud.ply',{})
        self.write(model/'best_validation.json',{'iteration':7000,'psnr':25.,'gs_seconds':8.,
            'manifest_sha256':report.digest(mpath),'protocol_sha256':report.digest(protocol_path),
            'chosen_after_training_iterations':15000})
        alignment={'fit_names':['0.png','1.png','2.png'],'scale':1.,'rotation':[x[:3] for x in identity[:3]],
                   'translation':[0.,0.,0.],'ate_rmse_over_reference_rms_radius':0.,'rotation_mean_deg':0.}
        for step in (7000,15000):
            self.write(model/f'evaluation/test_{step}/metrics.json',{'scene':'re10k-1','method':'vggt','split':'test',
                'iteration':step,'view_count':2,'gaussian_count':3,'pose_alignment':alignment,
                'psnr':21.,'ssim':.8,'lpips_vgg':.2,'per_view':[{'name':str(i)+'.png','psnr':21.,'ssim':.8,'lpips_vgg':.2} for i in (5,6)]})
        curve=self.root/model/'training_curve.jsonl'
        curve.write_text('\n'.join(json.dumps({'iteration':s,'loss':.1,'l1':.1,'gs_seconds':s/1000}) for s in range(100,15001,100)))
        return config,scene,self.root/model

    def test_complete_main_record_and_corrupt_selection(self):
        config,scene,model=self.make_main_fixture()
        row,vals=report.load_main(self.root,config,scene,'vggt')
        self.assertAlmostEqual(row['total_seconds'],25.6)
        self.assertEqual(row['initialization_raw_seconds'],5.)
        self.assertAlmostEqual(row['initialization_input_plan_excluded_seconds'],.4)
        self.assertEqual(row['best_validation_iteration'],7000)
        self.assertEqual(row['nate_percent'],0.)
        self.assertEqual(len(vals),8)
        value=report.read(model/'best_validation.json'); value['iteration']=15000
        self.write((model/'best_validation.json').relative_to(self.root),value)
        with self.assertRaisesRegex(ValueError,'selection'):
            report.load_main(self.root,config,scene,'vggt')

    def test_missing_checkpoint_or_source_hash_is_rejected(self):
        config,scene,model=self.make_main_fixture()
        (model/'point_cloud/iteration_5000/point_cloud.ply').unlink()
        with self.assertRaisesRegex(ValueError,'checkpoint'):
            report.load_main(self.root,config,scene,'vggt')

    def test_changed_lr_schedule_rejected(self):
        config,scene,model=self.make_main_fixture()
        protocol=report.read(model/'training_protocol.json')
        protocol['optimization']['position_lr_max_steps']=15000
        self.write((model/'training_protocol.json').relative_to(self.root),protocol)
        with self.assertRaisesRegex(ValueError,'Optimizer'):
            report.load_main(self.root,config,scene,'vggt')


if __name__=='__main__':
    unittest.main()
