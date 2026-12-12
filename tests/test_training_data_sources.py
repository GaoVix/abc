"""Separate real storage must retain the new shared CaPE reference."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from abc_minimal.config import TrainConfig, validate_train_config
from abc_minimal.dataloader import build_train_loader, build_val_loaders
from scripts.verify_h100_training_sources import verify_sources


class TrainingDataSourceTests(unittest.TestCase):
    def test_real_override_does_not_redirect_sim_or_require_overlay_real_dirs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);cache=root/'new';real=root/'old'
            for path in [real/'train_real', real/'val_real', cache/'train_sim', cache/'val_sim']:
                path.mkdir(parents=True)
            (cache/'norm_stats.json').write_text('{}')
            config=TrainConfig(cache_root=str(cache), real_cache_root=str(real),
                               mixture_preset='load_the_plates_into_the_dish_rack')
            validate_train_config(config, cache, root/'parent.pt')
            for split in ('train_real','val_real','train_sim','val_sim'):
                self.assertEqual(config.data_path(split), (real if split.endswith('_real') else cache)/split)

    def test_train_and_val_both_domains_load_one_new_mean(self):
        config=TrainConfig(cache_root='/new/cache',real_cache_root='/old/real',sim_cache_root='/unpacked/dataset',num_workers=0,batch_size=1,
                           mixture_preset='load_the_plates_into_the_dish_rack')
        config.model.use_cape=True
        config.model.cape_reference_frame='top_average'
        seen=[]
        def scan(root, task, model):
            seen.append(Path(root))
            return [(Path(root)/'episode',32,3,model.camera_keys,task,((0,'test'),))]
        stats={key:dict(mean=np.zeros(14),std=np.ones(14)) for key in ('state','actions')}
        scope=SimpleNamespace(rank=0,world=1)
        with patch('abc_minimal.dataloader.scan_episodes',side_effect=scan), \
             patch('abc_minimal.dataloader.require_camera_parameters'), \
             patch('abc_minimal.dataloader.load_camera_average',return_value=np.eye(4)) as mean:
            build_train_loader(config,config.resolve_mixture(),stats,scope,0,config.model)
            build_val_loaders(config,config.resolve_mixture(),stats,scope,config.model)
        self.assertEqual(seen,[Path('/old/real/train_real'),Path('/unpacked/dataset/train_sim'),
                               Path('/old/real/val_real'),Path('/unpacked/dataset/val_sim')])
        self.assertEqual(mean.call_count,4)
        self.assertTrue(all(call.args[0]==Path('/new/cache/camera_average.json') for call in mean.call_args_list))

    def test_physical_sim_root_ignores_overlay_val_sim_regular_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            cache,real=self.fixture(root)
            sim=root/'unpacked/dataset';sim.mkdir(parents=True)
            for split in ('train_sim','val_sim'):
                (cache/split).rename(sim/split)
            (cache/'val_sim').write_bytes(b'')
            config=TrainConfig(cache_root=str(cache),real_cache_root=str(real),sim_cache_root=str(sim),
                               mixture_preset='load_the_plates_into_the_dish_rack')
            (cache/'norm_stats.json').write_text('{}')
            validate_train_config(config,cache,root/'parent.pt')
            self.assertEqual(config.data_path('val_sim'),sim/'val_sim')
            report=verify_sources(cache,real,sim)
            self.assertEqual(report['splits']['val_sim']['episodes'],1)
            self.assertEqual(report['sim_cache_root'],str(sim))

    def test_bad_split_directory_is_reported_before_any_episode_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            cache,real=self.fixture(Path(directory))
            import shutil
            shutil.rmtree(cache/'val_sim')
            (cache/'val_sim').write_bytes(b'')
            with patch('abc_minimal.dataloader.scan_episodes') as scan:
                with self.assertRaisesRegex(ValueError,'not a directory.*val_sim'):
                    verify_sources(cache,real)
                scan.assert_not_called()

    def fixture(self, root):
        cache,real=root/'new',root/'old'
        splits={}
        for split in ('train_real','val_real','train_sim','val_sim'):
            episode=(real if split.endswith('_real') else cache)/split/'episode_test'
            episode.mkdir(parents=True)
            rows=np.zeros((40,28));rows.tofile(episode/'states_actions.bin')
            (episode/'combined_camera-images-rgb.mp4').write_bytes(b'original-video')
            full=root/(split+'_full.npz');np.savez(full,optimized_states=rows[:,:14])
            (episode/'episode_metadata.json').write_text(json.dumps(dict(task_name='test',
                sequence_ik=dict(state_result=str(full)))))
            description=dict(version=4,convention='opencv',reference_frame='top',pose_source='original_rgb_state',
                             camera_keys=['top','left','right'],ray_image_size=[2,2])
            (episode/'camera_parameters.json').write_text(json.dumps(description))
            dtype=np.dtype([('state','<f8',(14,)),('camera_to_world','<f4',(3,4,4))])
            np.save(episode/'camera_parameters.npy',np.zeros(40,dtype=dtype),allow_pickle=False)
            np.save(episode/'camera_directions.npy',np.zeros((3,3,2,2),dtype=np.float32),allow_pickle=False)
            splits[split]=dict(episodes=1,frames=40,usable_chunks=11)
        for split in ('train_real','val_real'):
            bad=cache/split/'episode_placeholder';bad.mkdir(parents=True)
            (bad/'states_actions.bin').write_bytes(b'')
        (cache/'calibrated_sim_setup.json').write_text(json.dumps(dict(stage='validated',splits=splits)))
        (cache/'camera_average.json').write_text(json.dumps(dict(reference_frame='top',camera_keys=['left','right'],
            rotation_mean='geodesic',top_from_average=np.eye(4).tolist())))
        return cache,real

    def test_preflight_reads_complete_original_real_not_empty_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            cache,real=self.fixture(Path(directory))
            mean=(cache/'camera_average.json').read_bytes()
            report=verify_sources(cache,real)
            self.assertEqual(report['splits']['val_real']['episodes'],1)
            self.assertEqual(report['splits']['train_real']['source'],str(real/'train_real'))
            self.assertEqual(mean,(cache/'camera_average.json').read_bytes())

    def test_preflight_rejects_zero_byte_video(self):
        with tempfile.TemporaryDirectory() as directory:
            cache,real=self.fixture(Path(directory))
            (real/'val_real/episode_test/combined_camera-images-rgb.mp4').write_bytes(b'')
            with self.assertRaisesRegex(ValueError,'zero-byte'):
                verify_sources(cache,real)

    def test_preflight_refuses_missing_validation_instead_of_skipping_it(self):
        with tempfile.TemporaryDirectory() as directory:
            cache,real=self.fixture(Path(directory))
            (real/'val_real/episode_test/states_actions.bin').write_bytes(b'')
            with self.assertRaisesRegex(ValueError,'val_real: expected'):
                verify_sources(cache,real)


if __name__=='__main__':
    unittest.main()
