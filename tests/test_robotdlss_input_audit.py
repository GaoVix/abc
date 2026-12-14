import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from abc_minimal.config import DiTConfig
from abc_minimal.policy import DiTInferencePolicy
from abc_minimal.preprocess import resize_pad_normalize
from scripts.audit_robotdlss_policy_inputs import InputAudit, pillow_rgb


class ActualPolicyImageAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audit = InputAudit(self.temp.name)
        keys = ('top', 'left', 'right')
        self.raw = {n: np.full((3, 768, 1024), 20+i*10, np.uint8) for i, n in enumerate(keys)}
        converted = {n: np.full((3, 512, 688), 120+i*30, np.uint8) for i, n in enumerate(keys)}
        boxes = {n: (8/3, 0, 688-8/3, 512) for n in keys}
        env = SimpleNamespace(_episode=0, _pending_seed=20260511,
            _last_info=dict(frame=0, time_s=0., previous_time_s=None, generator_context={}, banks={}),
            _env=SimpleNamespace(width=224, height=168, camera_keys=keys))
        self.audit.converted(env, self.raw, (converted, boxes))
        self.obs = dict(state=np.zeros(14, np.float32), prompt='task',
                        images={n: pillow_rgb(converted[n], boxes[n], (224, 168)) for n in keys})
        self.policy = object.__new__(DiTInferencePolicy)
        p = self.policy
        p.model_config = DiTConfig()
        p.norm_preset, p.device, p.diffusion_steps = 'imagenet', torch.device('cpu'), 10
        p.chunk_length, p.action_dim = 30, 14
        p.task_vec = torch.zeros(1, 512)
        p._prompt = 'task'
        p.set_prompt = lambda _: None
        p.norm_stats = {n: dict(mean=np.zeros(14, np.float32), std=np.ones(14, np.float32)) for n in ('state', 'actions')}

    def test_actual_infer_plain_and_rtc_reach_model_with_converted_tensors(self):
        audit = self.audit
        calls = []
        class Sampler:
            def sample_actions(self, batch, **kwargs):
                audit.sampler(batch, 'plain')
                calls.append(batch)
                return torch.zeros(1, 30, 14)
            def sample_actions_rtc(self, batch, prefix, **kwargs):
                audit.sampler(batch, 'rtc')
                calls.append(batch)
                return torch.zeros(1, 30, 14)
        self.policy.model = Sampler()
        record = audit.observation(self.obs, self.policy)
        audit.context.current = (record, self.obs, self.policy)
        self.policy.infer(self.obs)
        self.policy.infer(self.obs, action_prefix=np.zeros((4, 14), np.float32), prefix_length=4)
        self.assertEqual(len(calls), 2)
        report = json.loads((record['directory'] / 'audit.json').read_text())
        for n in self.raw:
            self.assertTrue(report['cameras'][n]['policy_rgb_differs_from_raw'])
            self.assertTrue(report['cameras'][n]['model_tensor_matches_policy_preprocessing'])
            self.assertEqual(report['cameras'][n]['model_tensor_shape'], [1, 3, 224, 224])
        self.assertEqual(report['policy_calls'], ['plain', 'rtc'])
        self.assertTrue((record['directory'] / 'comparison.jpg').exists())

    def test_bypass_using_raw_rgb_is_rejected(self):
        bad = dict(self.obs, images={n: pillow_rgb(v, None, (224, 168)) for n, v in self.raw.items()})
        with self.assertRaisesRegex(RuntimeError, 'not Pillow'):
            self.audit.observation(bad, self.policy)

    def test_camera_swap_or_model_tensor_corruption_is_rejected(self):
        record = self.audit.observation(self.obs, self.policy)
        self.audit.context.current = (record, self.obs, self.policy)
        images = {n: resize_pad_normalize(v).unsqueeze(0) for n, v in self.obs['images'].items()}
        images['left'], images['right'] = images['right'], images['left']
        with self.assertRaisesRegex(RuntimeError, 'tensor is not'):
            self.audit.sampler(dict(images=images), 'rtc')


if __name__ == '__main__':
    unittest.main()
