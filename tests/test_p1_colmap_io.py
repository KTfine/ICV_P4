"""CPU checks for camera geometry, split isolation, and export conventions."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_colmap_io import (normalize_scene_gauge, preprocess_transform, unproject_selected,
                          w2c_to_c2w, write_colmap_text, write_ply)
from p1_initialize import (colmap_frontend_options, endpoint_pairs, parse_args, project_path,
                           spatial_samples, train_frames, validate_compute_environment,
                           colmap_pairing_policy, validate_colmap_matching_mode)

TEST_TEMP = Path(__file__).resolve().parents[1] / "tmp"
TEST_TEMP.mkdir(exist_ok=True)

class GeometryTests(unittest.TestCase):
    def test_colmap_candidate_routes_cpu_and_preserves_existing_defaults(self):
        # No pycolmap import or device work: exercise the same option construction
        # with strict stand-ins for the verified 4.2 field locations.
        class Extraction:
            __slots__ = ("num_threads", "use_gpu", "gpu_index", "max_image_size", "sift")
            def __init__(self):
                self.sift = SimpleNamespace(max_num_features=8192)

        class Matching:
            __slots__ = ("num_threads", "use_gpu", "gpu_index")

        class Pairing:
            __slots__ = ("overlap", "quadratic_overlap", "loop_detection", "num_threads")
            def __init__(self):
                self.num_threads = -1

        class Exhaustive:
            __slots__ = ("block_size", "num_threads")
            def __init__(self):
                self.num_threads = -1

        api = SimpleNamespace(FeatureExtractionOptions=Extraction, FeatureMatchingOptions=Matching,
                              SequentialPairingOptions=Pairing, ExhaustivePairingOptions=Exhaustive,
                              Device=SimpleNamespace(cpu="CPU", cuda="CUDA"))
        common = ["--scene", "unused.json", "--method", "colmap"]
        defaults = parse_args(common)
        self.assertEqual((defaults.colmap_device, defaults.colmap_max_features, defaults.seed), ("cuda",8192,42))
        self.assertFalse(defaults.quadratic_overlap)
        self.assertEqual(defaults.colmap_max_runtime_seconds, 1800)
        ex, match, pairs, device = colmap_frontend_options(api, defaults, 1920,1280)
        self.assertEqual(device, "CUDA")
        self.assertTrue(ex.use_gpu and match.use_gpu)
        self.assertEqual(ex.sift.max_num_features, 8192)
        self.assertEqual(ex.max_image_size, 3200)
        candidate = parse_args(common + ["--colmap-device", "cpu", "--colmap-max-features", "4096",
                                         "--quadratic-overlap", "--seed", "0"])
        ex, match, pairs, device = colmap_frontend_options(api, candidate, 256,256)
        self.assertEqual(device, "CPU")
        self.assertFalse(ex.use_gpu or match.use_gpu)
        self.assertEqual(ex.sift.max_num_features, 4096)
        self.assertEqual((ex.num_threads,match.num_threads,pairs.num_threads), (4,4,4))
        self.assertEqual((pairs.overlap,pairs.quadratic_overlap,pairs.loop_detection), (10,True,False))
        self.assertEqual((candidate.seed,candidate.colmap_camera_model), (0,"SIMPLE_PINHOLE"))
        with self.assertRaisesRegex(RuntimeError,"separately timed runner"):
            colmap_frontend_options(SimpleNamespace(), candidate, 256,256)
        exhaustive = parse_args(common + ["--colmap-matching", "exhaustive"])
        ex, match, pairs, device = colmap_frontend_options(api, exhaustive, 1558, 1038)
        self.assertEqual((device, pairs.block_size, pairs.num_threads), ("CUDA", 50, 4))
        self.assertEqual(ex.sift.max_num_features, 8192)
        policy = colmap_pairing_policy(exhaustive, pairs, 210)
        self.assertEqual(policy["exhaustive_candidate_pair_count"], 21945)
        self.assertIsNone(policy["sequential_overlap"])
        for extra in (["--quadratic-overlap"], ["--loop-endpoints", "10"], ["--overlap", "4"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_colmap_matching_mode(parse_args(common + ["--colmap-matching", "exhaustive"] + extra))

    def test_cpu_mode_cannot_expose_gpu_or_bypass_network_guard(self):
        cpu = parse_args(["--scene","unused.json","--method","colmap","--colmap-device","cpu"])
        network = parse_args(["--scene","unused.json","--method","vggt","--colmap-device","cpu"])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":""}):
            self.assertEqual(validate_compute_environment(cpu), "")
            with self.assertRaisesRegex(RuntimeError,"run_gpu.sh"):
                validate_compute_environment(network)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"GPU-test"}):
            with self.assertRaisesRegex(RuntimeError,"no exposed GPU"):
                validate_compute_environment(cpu)
            self.assertEqual(validate_compute_environment(network), "GPU-test")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"GPU-one,GPU-two"}):
            with self.assertRaisesRegex(RuntimeError,"exactly one"):
                validate_compute_environment(network)

    def test_depth_reprojects_with_nonidentity_camera(self):
        K = np.array([[113., 0, 4], [0, 107., 3], [0, 0, 1]])
        c2w = np.eye(4)
        c2w[:3, :3] = Rotation.from_euler("xyz", [15, -30, 5], degrees=True).as_matrix()
        c2w[:3, 3] = [3, 1, -2]
        depth = np.linspace(.5, 6, 48).reshape(6, 8)
        ys, xs = np.array([0, 2, 5]), np.array([1, 4, 7])
        world = unproject_selected(depth, K, c2w, ys, xs)
        ext = np.linalg.inv(c2w)
        cam = world @ ext[:3, :3].T + ext[:3, 3]
        projected = cam @ K.T
        np.testing.assert_allclose(projected[:, :2] / projected[:, 2:], np.stack([xs, ys], 1), atol=1e-11)
        np.testing.assert_allclose(cam[:, 2], depth[ys, xs], atol=1e-12)
        np.testing.assert_allclose(w2c_to_c2w(ext[:3]), c2w, atol=1e-12)

    def test_network_intrinsics_restore_actual_resolution(self):
        for method, width, height, nw, nh in [("vggt",1920,1280,518,350),
                                              ("vggt",256,256,518,518),
                                              ("omega",1920,1280,512,336),
                                              ("omega",256,256,416,416)]:
            A = preprocess_transform(method, width, height, nw, nh)
            K = np.array([[width*.8,0,width/2],[0,height*.9,height/2],[0,0,1.]])
            K_net = A @ K
            np.testing.assert_allclose(np.linalg.inv(A) @ K_net, K)
            np.testing.assert_allclose(K_net[:2,2], [nw/2, nh/2])
        # A changed loader must fail instead of silently corrupting focal lengths.
        with self.assertRaises(ValueError):
            preprocess_transform("vggt", 1920, 1280, 518, 336)

    def test_crop_offsets_are_included(self):
        A = preprocess_transform("vggt", 256, 512, 518, 518)
        np.testing.assert_allclose(A @ [128, 256, 1], [259,259,1])
        A = preprocess_transform("omega", 1200, 300, 592, 288)
        np.testing.assert_allclose(A @ [600,150,1], [296,144,1])

    def test_colmap_wxyz_translation_and_empty_observations(self):
        c2w = np.eye(4)
        c2w[:3,:3] = Rotation.from_euler("y", 40, degrees=True).as_matrix()
        c2w[:3,3] = [1,2,3]
        cam = {"name":"frame.png","width":640,"height":480,
               "K":[[500,0,320],[0,510,240],[0,0,1]],"c2w":c2w.tolist()}
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temp:
            write_colmap_text(temp, [cam], np.array([[0.,1.,2.]]), np.array([[12,34,56]]))
            camera_tokens = Path(temp,"cameras.txt").read_text().splitlines()[1].split()
            np.testing.assert_allclose([float(v) for v in camera_tokens[-2:]], [320.5,240.5])
            image_lines = Path(temp,"images.txt").read_text().splitlines()
            tokens = image_lines[1].split()
            wxyz = np.array([float(v) for v in tokens[1:5]])
            R = Rotation.from_quat(np.r_[wxyz[1:],wxyz[0]]).as_matrix()
            t = np.array([float(v) for v in tokens[5:8]])
            ext = np.linalg.inv(c2w)
            np.testing.assert_allclose(R, ext[:3,:3], atol=1e-12)
            np.testing.assert_allclose(t, ext[:3,3], atol=1e-12)
            self.assertEqual(image_lines[2], "")
            ply = Path(temp,"points3D.ply").read_bytes()
            header, payload = ply.split(b"end_header\n", 1)
            self.assertIn(b"element vertex 1", header)
            self.assertEqual(len(payload), 27)
            self.assertEqual(list(payload[-3:]), [12,34,56])

    def test_train_only_interface_drops_reference_information(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temp:
            frames = []
            for i in range(10):
                p = Path(temp,f"{i}.png")
                p.touch()
                frames.append({"name":p.name,"image_path":str(p),
                               "split":"test" if i == 5 else "val" if i == 8 else "train",
                               "K": "DO NOT READ", "c2w": "DO NOT READ"})
            result = train_frames({"frames":frames,"width":256,"height":256}, Path(temp))
            self.assertEqual(len(result), 8)
            self.assertNotIn("5.png", [f["name"] for f in result])
            self.assertNotIn("8.png", [f["name"] for f in result])
            self.assertTrue(all("K" not in f and "c2w" not in f for f in result))

    def test_gauge_normalization_preserves_projection_and_sets_extent(self):
        cameras = []
        K = np.array([[250.,0,128.],[0,260.,128.],[0,0,1.]])
        for i in range(4):
            pose = np.eye(4)
            pose[:3,:3] = Rotation.from_euler("y", i * 4, degrees=True).as_matrix()
            pose[:3,3] = [12.+i*.1,-3.+i*.05,2.]
            cameras.append({"name":str(i),"K":K.tolist(),"c2w":pose.tolist()})
        xyz = np.array([[12.,-3.,4.],[13.,-2.,5.],[11.,-3.5,6.]])
        new_cameras, new_xyz, record = normalize_scene_gauge(cameras, xyz)
        for before, after in zip(cameras,new_cameras):
            def project(camera, points):
                ext = np.linalg.inv(np.asarray(camera["c2w"]))
                local = points @ ext[:3,:3].T + ext[:3,3]
                uvw = local @ K.T
                return uvw[:,:2] / uvw[:,2:]
            np.testing.assert_allclose(project(before,xyz),project(after,new_xyz),atol=1e-10)
            np.testing.assert_allclose(np.array(before["c2w"])[:3,:3],np.array(after["c2w"])[:3,:3])
        centers = np.array([c["c2w"] for c in new_cameras])[:,:3,3]
        np.testing.assert_allclose(centers.mean(0),0,atol=1e-12)
        self.assertAlmostEqual(1.1*np.linalg.norm(centers,axis=1).max(),10.)
        matrix = np.asarray(record["original_to_normalized"])
        np.testing.assert_allclose(xyz @ matrix[:3,:3].T+matrix[:3,3],new_xyz)
        self.assertFalse(record["uses_reference_poses"])
        with self.assertRaises(ValueError):
            normalize_scene_gauge([cameras[0],cameras[0]],xyz)

    def test_loop_pairs_are_training_endpoints_only(self):
        frames = [{"name":f"{i:03}.png"} for i in range(30)]
        pairs = endpoint_pairs(frames,10)
        self.assertEqual(len(pairs),100)
        self.assertTrue(all(int(a[:3])<10 and int(b[:3])>=20 for a,b in pairs))
        self.assertEqual(endpoint_pairs(frames,0),[])
        with self.assertRaises(ValueError):
            endpoint_pairs(frames,16)

    def test_external_paths_are_rejected_before_file_stat(self):
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError,"inside the new project"):
                project_path(root,root.parent/"outside.png")
            frames = [{"name":f"{i}.png","image_path":str(root.parent/f"{i}.png"),"split":"train"}
                      for i in range(3)]
            with self.assertRaisesRegex(ValueError,"inside the new project"):
                train_frames({"frames":frames,"width":256,"height":256},root)

    def test_spatial_sampling_preserves_all_valid_and_spreads_budget(self):
        mask = np.ones((100,100), dtype=bool)
        ys,xs = spatial_samples(mask,100,np.random.default_rng(42))
        self.assertEqual(len(ys),100)
        self.assertEqual(len(set(zip(ys.tolist(),xs.tolist()))),100)
        self.assertEqual(len(set(zip((ys//10).tolist(),(xs//10).tolist()))),100)
        mask[:] = False
        mask[1,2] = mask[5,6] = True
        ys,xs = spatial_samples(mask,10,np.random.default_rng(42))
        self.assertEqual(set(zip(ys.tolist(),xs.tolist())), {(1,2),(5,6)})


if __name__ == "__main__":
    unittest.main()
