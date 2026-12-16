import unittest
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scripts.compare_robotdlss_alpha_repeats import array_comparison, encoded_controls, compare


class RepeatComparisonTests(unittest.TestCase):
    def test_tiny_float_and_length_differences_are_not_hidden(self):
        old=np.zeros((3,14),dtype=np.float64)
        new=old.copy();new[1,4]=np.nextafter(0.,1.)
        result=array_comparison(old,new)
        self.assertFalse(result['identical'])
        self.assertEqual(result['first_differing_row'],1)
        self.assertFalse(array_comparison(old,old[:2])['identical'])
        self.assertTrue(array_comparison(old,old.copy())['identical'])

    def test_controls_follow_native_scalar_gripper_scaling_and_index_order(self):
        actions=np.random.default_rng(7).normal(size=(20,14)).astype(np.float32)
        layout=dict(nu=16,control_indices=list(range(14))[::-1],gripper_indices=[6,13],gripper_scale=.0475)
        encoded=encoded_controls(actions,layout)
        for step in range(len(actions)):
            for i,index in enumerate(layout['control_indices']):
                target=actions[step,i]
                if i in (6,13):target=target*.0475
                self.assertEqual(encoded[step,index],target)
        np.testing.assert_array_equal(encoded[:,14:],0)

    def test_comparison_finds_later_rgb_and_executed_action_divergence(self):
        with tempfile.TemporaryDirectory() as directory:
            paths=[Path(directory)/name for name in ('old','new')]
            layout=dict(nq=1,nv=1,nu=14,control_indices=list(range(14)),gripper_indices=[6,13],gripper_scale=.0475)
            runtime=dict(strict=True,matmul_tf32=False,cudnn_tf32=False,flash_sdp=False,mem_efficient_sdp=False,math_sdp=True)
            for branch,path in enumerate(paths):
                path.mkdir()
                receipt=dict(initial_hashes={},physics={},checkpoint='same',world_seed=20260580,policy_seed=186109139,trajectory_layout=layout,policy_runtime=runtime)
                (path/'result.json').write_text(json.dumps(dict(alpha_sim_weight=.015625,success=True,steps=2,receipt=receipt)))
                (path/'effective_config.json').write_text(json.dumps(dict(output_dir=str(path),diffusion_steps=10)))
                actions=np.zeros((2,14),np.float32)
                if branch:actions[1,2]=.5
                controls=encoded_controls(actions,layout)
                trace=np.zeros((3,16));trace[1:,2:]=controls
                np.savez(path/'trajectory.npz',state=trace,time=[0,.034,.068])
                np.savez(path/'executed_actions.npz',action=actions)
                observations=[];memory=[]
                for frame in range(2):
                    folder=path/'policy_observations'/f'{frame:04d}';folder.mkdir(parents=True)
                    hashes={}
                    for camera in ('top','left','right'):
                        hashes[camera]={}
                        for kind in ('sim','converted','policy'):
                            image=np.zeros((2,3,3),np.uint8)
                            if branch and frame==1 and camera=='left' and kind=='converted':image[0,0,0]=1
                            Image.fromarray(image).save(folder/f'{camera}_{kind}.png')
                            hashes[camera][kind]=hashlib.sha256(image.transpose(2,0,1).tobytes()).hexdigest()
                    observations.append(dict(frame=frame,time_s=frame*.034,hashes=hashes))
                    memory.append(dict(temporal=True,memory=True,anchor_time_s=0,time_s=frame*.034,previous_time_s=0 if frame else None,generator_context={c:dict(memory_supplied=bool(frame)) for c in ('top','left','right')}))
                (path/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in observations))
                memory_path=path/'run/robotdlss/episode_000_seed20260580/memory.jsonl';memory_path.parent.mkdir(parents=True)
                memory_path.write_text(''.join(json.dumps(r)+'\n' for r in memory))
            report=compare(*paths)
            self.assertFalse(report['full_recorded_reproduction'])
            self.assertEqual(report['rgb']['left']['converted']['first_differing_frame'],1)
            self.assertTrue(report['rgb']['left']['policy']['identical'])
            self.assertEqual(report['executed_simulator_controls']['first_differing_row'],1)
            self.assertEqual(report['saved_png_hashes_verified'],36)


if __name__=='__main__':unittest.main()
