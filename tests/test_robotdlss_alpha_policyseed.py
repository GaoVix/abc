import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.run_robotdlss_alpha_policyseed import audit_rgb_memory, select_candidates


class PolicySeedAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.case = Path(self.temp.name)
        self.receipt = dict(world_seed=20260580, observations=2)
        self.observations = []
        for i in range(2):
            folder = self.case/'policy_observations'/f'{i:04d}'
            folder.mkdir(parents=True)
            hashes = {}
            for j, cam in enumerate(('top', 'left', 'right')):
                hashes[cam] = {}
                for kind, value in [('sim', 20+i+j), ('converted', 100+i+j), ('policy', 60+i+j)]:
                    image = np.full((2, 3, 3), value, dtype=np.uint8)
                    Image.fromarray(image).save(folder/f'{cam}_{kind}.png')
                    hashes[cam][kind] = hashlib.sha256(image.transpose(2, 0, 1).tobytes()).hexdigest()
            self.observations.append(dict(frame=i, time_s=i*.51, hashes=hashes))
        self.memory = [dict(time_s=i*.51, previous_time_s=0. if i else None,
            temporal=True, memory=True, anchor_time_s=0,
            generator_context={cam: dict(memory_supplied=bool(i)) for cam in ('top', 'left', 'right')})
            for i in range(2)]
        self.memory_file = self.case/'run/robotdlss/episode_000_seed20260580/memory.jsonl'
        self.memory_file.parent.mkdir(parents=True)
        self.write_records()

    def write_records(self):
        (self.case/'observations.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in self.observations))
        self.memory_file.write_text(''.join(json.dumps(x)+'\n' for x in self.memory))

    def test_real_saved_pixels_and_memory_are_accepted(self):
        self.assertEqual(audit_rgb_memory(self.case, .5, self.receipt)['rgb_mix_frames_checked'], 6)

    def test_rehashed_wrong_policy_pixel_is_still_rejected(self):
        path = self.case/'policy_observations/0001/top_policy.png'
        image = np.array(Image.open(path)); image[0, 0, 0] += 1
        Image.fromarray(image).save(path)
        self.observations[1]['hashes']['top']['policy'] = hashlib.sha256(image.transpose(2, 0, 1).tobytes()).hexdigest()
        self.write_records()
        with self.assertRaises(AssertionError):
            audit_rgb_memory(self.case, .5, self.receipt)

    def test_memory_reset_or_missing_context_is_rejected(self):
        self.memory[1]['previous_time_s'] = None
        self.write_records()
        with self.assertRaises(AssertionError):
            audit_rgb_memory(self.case, .5, self.receipt)
        self.memory[1]['previous_time_s'] = 0.
        self.memory[1]['generator_context']['left']['memory_supplied'] = False
        self.write_records()
        with self.assertRaises(AssertionError):
            audit_rgb_memory(self.case, .5, self.receipt)

    def test_inference_count_schedule_cannot_enter_fixed_alpha_sweep(self):
        self.receipt['alpha_schedule'] = dict(initial_inferences=10)
        with self.assertRaises(AssertionError):
            audit_rgb_memory(self.case, .5, self.receipt)

    def test_candidate_screen_excludes_wrong_checkpoint_settings_and_raw_failures(self):
        def record(seed, steps, **extra):
            return dict(policy_seed=seed, world69_steps=steps, world69_success=True,
                        checkpoint_match=True, config_diff=[], worlds=100, **extra)
        rows = [record(186109139, 1), record(21, 1200), record(22, 1100)]
        for key, value in [('checkpoint_match', False), ('config_diff', ['diffusion_steps']),
                           ('world69_success', False), ('worlds', 70)]:
            item = record(30+len(rows), 10); item[key] = value; rows.append(item)
        self.assertEqual([r['policy_seed'] for r in select_candidates(rows)], [22, 21])


if __name__ == '__main__':
    unittest.main()
