"""Real and sim share full-trajectory noise scales and preserve clean labels."""

import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from abc_minimal.config import DiTConfig, FlowConfig, TrainConfig
from abc_minimal.dataloader import EpisodeDataset, build_train_loader, full_sequence_state_stds


class JointStateNoiseTests(unittest.TestCase):
    def fixture(self, root, split, hole=False):
        states = np.arange(80)[:, None] * np.linspace(.01, .14, 14)[None]
        if hole:
            states[35] = np.nan
        full = root / (split + '_full.npz')
        bases = np.stack([np.eye(4), np.eye(4)])
        np.savez_compressed(full, optimized_states=states, frame_indices=np.arange(80),
                            base_mode='xml', solver='trust-constr', camera_from_base=bases)
        for begin, end in ((0, 32), (40, 80)):
            episode = root / split / f'episode_test_frames_{begin:06d}_{end:06d}'
            episode.mkdir(parents=True)
            rows = np.concatenate([states[begin:end], np.full((end-begin, 14), 2.)], axis=1)
            rows.tofile(episode / 'states_actions.bin')
            (episode / 'episode_metadata.json').write_text(json.dumps(dict(
                task_name='test', source_frame_range=[begin, end], sequence_ik=dict(
                    source_episode='episode_test', state_result=str(full), base_mode='xml',
                    state_solver='trust-constr', camera_from_base=bases.tolist()))))
        return states

    def dataset(self, root, split, train=True, sim_noise=False):
        stats = {k: dict(mean=np.zeros(14), std=np.ones(14)) for k in ('state', 'actions')}
        return EpisodeDataset(root / split, stats, train, 'test', 0., DiTConfig(),
                              state_noise_snr=40, state_noise_sim=sim_noise)

    def test_real_and_sim_use_the_same_complete_ik_sequence_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            states = self.fixture(root, 'train_real', hole=True)
            self.fixture(root, 'train_sim', hole=True)
            real = self.dataset(root, 'train_real')
            sim = self.dataset(root, 'train_sim', sim_noise=True)
            expected = np.std(states[np.isfinite(states).all(axis=1)], axis=0) * .01
            expected[[6, 13]] = 0
            np.testing.assert_array_equal(real.state_noise_std, sim.state_noise_std)
            np.testing.assert_allclose(real.state_noise_std, np.tile(expected, (2, 1)), rtol=1e-14)
            self.assertFalse(np.allclose(expected[:6], np.std(states[:32], axis=0)[:6] * .01))

    def test_fully_finite_real_scale_is_exactly_the_original_calculation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            states = self.fixture(root, 'train_real')
            dataset = self.dataset(root, 'train_real')
            expected = np.std(states, axis=0) * .01
            expected[[6, 13]] = 0
            np.testing.assert_array_equal(dataset.state_noise_std, np.tile(expected, (2, 1)))

    def test_original_real_only_default_and_clean_validation_are_preserved(self):
        self.assertFalse(FlowConfig().state_noise_sim)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('train_real', 'train_sim', 'val_real', 'val_sim'):
                self.fixture(root, split)
            self.assertIsNotNone(self.dataset(root, 'train_real').state_noise_std)
            self.assertIsNone(self.dataset(root, 'train_sim').state_noise_std)
            for split in ('val_real', 'val_sim'):
                self.assertIsNone(self.dataset(root, split, train=False, sim_noise=True).state_noise_std)

    def test_noise_changes_only_twelve_input_joints_not_grippers_or_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, 'train_sim')
            dataset = self.dataset(root, 'train_sim', sim_noise=True)
            images = {cam: torch.zeros(3, 8, 8) for cam in dataset.camera_keys}
            torch.manual_seed(123)
            with patch('abc_minimal.dataloader.decode_frame', return_value=images), \
                 patch('abc_minimal.dataloader.augment_and_normalize', side_effect=lambda x, *a, **k: x):
                sample = dataset[0]
            state = sample['state'].numpy()
            self.assertTrue(np.all(state[[*range(6), *range(7, 13)]] != 0))
            np.testing.assert_array_equal(state[[6, 13]], [0., 0.])
            np.testing.assert_allclose(sample['actions'].numpy(), 2. / (1. + 1e-6), rtol=1e-7)

    def test_nonfinite_retained_rows_are_rejected_not_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root, 'train_sim')
            episode = next((root / 'train_sim').iterdir())
            rows = np.fromfile(episode / 'states_actions.bin').reshape(-1, 28)
            rows[0, 0] = np.nan
            rows.tofile(episode / 'states_actions.bin')
            with self.assertRaisesRegex(ValueError, 'retained IK state contains nonfinite'):
                self.dataset(root, 'train_sim', sim_noise=True)

    def test_train_loader_passes_sim_noise_option_to_both_domains(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('train_real', 'train_sim'):
                self.fixture(root, split)
            config = TrainConfig(cache_root=str(root), mixture_preset='load_the_plates_into_the_dish_rack',
                                 batch_size=2, num_workers=0, train_steps=1)
            config.flow.state_noise_snr = 40
            config.flow.state_noise_sim = True
            stats = {k: dict(mean=np.zeros(14), std=np.ones(14)) for k in ('state', 'actions')}
            _, datasets = build_train_loader(config, config.resolve_mixture(), stats,
                                              SimpleNamespace(rank=0, world=4), 0, config.model)
            self.assertTrue(all(dataset.state_noise_std is not None for dataset in datasets))


if __name__ == '__main__':
    unittest.main()
