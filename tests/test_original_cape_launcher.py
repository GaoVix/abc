"""Use the original launcher without moving runtime caches or changing the recipe."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import tyro

from abc_minimal.config import TrainConfig


class OriginalLauncherTests(unittest.TestCase):
    def fixture(self, root, calibrated):
        repo, cache, original = root/'repo', root/'cache', root/'original'
        binary=repo/'.venv/bin';binary.mkdir(parents=True);cache.mkdir()
        for name in ('train_cape_wrist_noise.sh','train_cape_calibrated_sim_h100.sh'):
            shutil.copyfile(Path(__file__).resolve().parents[1]/name,repo/name)
        (binary/'python').write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
        (binary/'wandb').write_text('#!/bin/sh\nexit 0\n')
        capture=root/'args.json'
        (binary/'torchrun').write_text('#!'+sys.executable+'\n'+'''import os,json,sys
from pathlib import Path
keys=['XDG_CACHE_HOME','HF_HOME','TORCH_HOME','TORCHINDUCTOR_CACHE_DIR',
      'TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','WANDB_CACHE_DIR','WANDB_CONFIG_DIR']
Path(os.environ['CAPTURE']).write_text(json.dumps(dict(args=sys.argv[1:],env={k:os.environ.get(k) for k in keys})))
''')
        for path in binary.iterdir():path.chmod(0o755)
        real,sim=(root/'real',root/'sim') if calibrated else (cache,cache)
        for split in ('train_real','val_real','train_sim','val_sim'):
            episode=(real if split.endswith('_real') else sim)/split/'episode_one'
            episode.mkdir(parents=True)
            result=root/(split+'.npz');result.write_bytes(b'fixture-provenance')
            metadata=dict(source_frame_range=[0,40],sequence_ik=dict(source_episode='episode_source',
                base_mode='xml',state_solver='trust-constr',action_solver='trust-constr',state_result=str(result)))
            (episode/'episode_metadata.json').write_text(json.dumps(metadata))
            raw=original/split/'episode_source';raw.mkdir(parents=True)
            (raw/'states_actions.bin').write_bytes(b'fixture-original-state')
        filters=dict(position_tolerance_mm=.1,rotation_tolerance_deg=.1,jump_threshold_deg=30.,chunk_length=30)
        (cache/'config.json').write_text(json.dumps(dict(base_mode='xml',filters=filters)))
        (cache/'summary.json').write_text(json.dumps(dict(status='complete',failed=0,base_mode='xml',
            sim_handling='calibrated_three_stage_ik' if calibrated else 'original',
            totals=dict(usable_chunks=44 if calibrated else 5488467))))
        (cache/'camera_average.json').write_text('{}')
        (cache/'calibrated_sim_setup.json').write_text(json.dumps(dict(stage='validated',splits={
            s:dict(episodes=1,usable_chunks=11) for s in ('train_real','val_real','train_sim','val_sim')})))
        (root/'parent.pt').write_bytes(b'fixture-parent')
        env=dict(os.environ,DATA_ROOT=str(cache),SOURCE_ROOT=str(original),PRETRAINED_CKPT=str(root/'parent.pt'),
                 TRAIN_OUTPUT_DIR=str(root/'output'),SKIP_CAMERA_PREPARE='1',PROBE_BATCH_SIZE='0',PREPARE_ONLY='0',
                 CAPTURE=str(capture),TMPDIR='/tmp',BATCH_SIZE='88',MIXTURE_PRESET='load_the_plates_into_the_dish_rack')
        for key in ('TIMEOFFSET_CASE','REAL_CACHE_ROOT','SIM_CACHE_ROOT','SIM_STATE_NOISE'):
            env.pop(key,None)
        if calibrated:env.update(REAL_CACHE_ROOT=str(real),SIM_CACHE_ROOT=str(sim))
        keys=('XDG_CACHE_HOME','HF_HOME','TORCH_HOME','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR',
              'TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','WANDB_CACHE_DIR','WANDB_CONFIG_DIR')
        for key in keys:env[key]=str(root/'existing-node-cache'/key)
        return repo,cache,real,sim,env,capture

    def test_original_and_calibrated_commands_keep_recipe_and_node_caches(self):
        configs=[]
        with tempfile.TemporaryDirectory() as directory:
            parent=Path(directory)/'shared_parent.pt';parent.write_bytes(b'fixture-parent')
            for calibrated in (False,True):
                repo,cache,real,sim,env,capture=self.fixture(Path(directory)/str(calibrated),calibrated)
                env['PRETRAINED_CKPT']=str(parent)
                script='train_cape_calibrated_sim_h100.sh' if calibrated else 'train_cape_wrist_noise.sh'
                result=subprocess.run(['bash',str(repo/script)],env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                data=json.loads(capture.read_text())
                self.assertTrue(all(value==env[key] for key,value in data['env'].items()))
                args=data['args'];config=tyro.cli(TrainConfig,args=args[args.index('train.py')+1:])
                configs.append(asdict(config))
                self.assertEqual(config.flow.state_noise_sim,calibrated)
                self.assertEqual(config.batch_size,88)
                self.assertEqual(config.num_workers,16)
                self.assertEqual(config.train_steps,100000)
                self.assertTrue(config.compile)
                if calibrated:
                    self.assertEqual(config.data_path('val_sim'),sim/'val_sim')
                    self.assertEqual(config.data_path('val_real'),real/'val_real')
            def flatten(value,prefix=''):
                out={}
                for k,v in value.items():
                    k=prefix+k
                    out.update(flatten(v,k+'.') if isinstance(v,dict) else {k:v})
                return out
            a,b=map(flatten,configs)
            changed={key for key in a if a[key]!=b[key]}
            self.assertEqual(changed,{'cache_root','output_dir','real_cache_root','sim_cache_root',
                                      'flow.state_noise_sim'})

    def test_bad_physical_validation_directory_stops_before_torchrun(self):
        with tempfile.TemporaryDirectory() as directory:
            repo,cache,real,sim,env,capture=self.fixture(Path(directory),True)
            (sim/'val_sim').rename(sim/'saved_val_sim');(sim/'val_sim').write_bytes(b'')
            result=subprocess.run(['bash',str(repo/'train_cape_calibrated_sim_h100.sh')],env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('not a directory',result.stderr)
            self.assertFalse(capture.exists())

    def test_calibrated_data_cannot_regenerate_sidecars_using_old_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            repo,cache,real,sim,env,capture=self.fixture(Path(directory),True)
            env['SKIP_CAMERA_PREPARE']='0'
            result=subprocess.run(['bash',str(repo/'train_cape_wrist_noise.sh')],env=env,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('existing prepared camera sidecars',result.stderr)
            self.assertFalse(capture.exists())


if __name__=='__main__':
    unittest.main()
