"""Sequence/joint lookup, units, clean geometry and the matched MAIN launcher."""

import csv
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
import tyro

from abc_minimal.config import DiTConfig, TrainConfig, validate_train_config
from abc_minimal.dataloader import EpisodeDataset, build_train_loader, build_val_loaders
from abc_minimal.joint_uncertainty import (
    JOINT_COLUMNS, STD_COLUMNS, load_uncertainty_csv, sequence_uncertainty_stds,
)


REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / 'assets/joint_uncertainty'


def write_table(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['episode', 'states_in_median', *STD_COLUMNS])
        writer.writeheader()
        for episode, values in records:
            writer.writerow(dict(episode=episode, states_in_median=50, **dict(zip(STD_COLUMNS, values))))


class JointUncertaintyTests(unittest.TestCase):
    def fixture(self, root):
        table = root / 'sigma.csv'
        write_table(table, [('episode_a', np.arange(1, 13)), ('episode_b', np.arange(1, 13) * 2)])
        for split in ('train_real', 'train_sim', 'val_real', 'val_sim'):
            for sequence in ('a', 'b'):
                for begin, end in ((0, 32), (40, 80)):
                    episode = root / split / f'episode_{sequence}_frames_{begin:06d}_{end:06d}'
                    episode.mkdir(parents=True)
                    rows = np.tile(np.arange(28, dtype=np.float64), (end-begin, 1))
                    rows.tofile(episode / 'states_actions.bin')
                    (episode / 'episode_metadata.json').write_text(json.dumps(dict(
                        task_name='test', source_frame_range=[begin, end],
                        sequence_ik=dict(source_episode=f'episode_{sequence}'))))
        return table

    def dataset(self, root, split='train_real', **kwargs):
        stats = {k: dict(mean=np.zeros(14), std=np.ones(14)) for k in ('state', 'actions')}
        return EpisodeDataset(root / split, stats, train=split.startswith('train'),
                              default_task_name='test', mask_state_ratio=0., model_config=DiTConfig(),
                              state_noise_uncertainty_path=str(root / 'sigma.csv'), **kwargs)

    def test_exact_units_joint_order_and_shared_source_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            data = self.dataset(root)
            expected = np.deg2rad(np.arange(1, 13))
            np.testing.assert_array_equal(data.state_noise_std[:2, JOINT_COLUMNS], np.tile(expected, (2, 1)))
            np.testing.assert_array_equal(data.state_noise_std[2:, JOINT_COLUMNS], np.tile(expected * 2, (2, 1)))
            np.testing.assert_array_equal(data.state_noise_std[:, [6, 13]], np.zeros((4, 2)))

    def test_sim_and_validation_stay_clean_without_needing_real_table_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            self.assertIsNotNone(self.dataset(root).state_noise_std)
            for split in ('train_sim', 'val_real', 'val_sim'):
                with self.subTest(split=split):
                    with patch('abc_minimal.joint_uncertainty.load_uncertainty_csv', side_effect=AssertionError('not real train')):
                        self.assertIsNone(self.dataset(root, split).state_noise_std)

    def test_actual_sample_uses_sigma_once_and_keeps_actions_grippers_geometry_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            scale = 0.20119797245498616
            data = self.dataset(root, state_noise_uncertainty_scale=scale)
            data.use_cape = True
            data.cape_cameras = ('left', 'right')
            images = {cam: torch.zeros(3, 8, 8) for cam in data.camera_keys}
            rays = {cam: torch.full((6, 8, 8), 3.) for cam in data.cape_cameras}
            def augment(images, *args, **kwargs):
                return images, kwargs['plucker_maps']
            torch.manual_seed(127)
            generator = torch.Generator().manual_seed(torch.initial_seed() ^ 0x524454)
            expected = np.arange(14, dtype=np.float64)
            expected[JOINT_COLUMNS] += torch.randn(12, generator=generator).numpy() * (np.deg2rad(np.arange(1, 13)) * scale)
            with patch('abc_minimal.dataloader.decode_frame', return_value=images), \
                 patch('abc_minimal.dataloader.episode_plucker', return_value=rays) as geometry, \
                 patch('abc_minimal.dataloader.augment_and_normalize', side_effect=augment):
                sample = data[0]
            np.testing.assert_allclose(sample['state'].numpy(), expected / (1 + 1e-6), rtol=1e-6)
            np.testing.assert_array_equal(geometry.call_args.args[2], np.arange(14))
            np.testing.assert_array_equal(sample['state'].numpy()[[6, 13]], (np.array([6., 13.]) / (1 + 1e-6)).astype(np.float32))
            np.testing.assert_allclose(sample['actions'].numpy(), np.tile(np.arange(14, 28) / (1 + 1e-6), (30, 1)))
            for cam in rays:
                torch.testing.assert_close(sample['plucker'][cam], rays[cam])

    def test_one_global_scale_preserves_all_uncertainty_ratios(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            base = self.dataset(root).state_noise_std
            for scale in (0., .20119797245498616, .5, 1., 2.):
                with self.subTest(scale=scale):
                    scaled = self.dataset(root, state_noise_uncertainty_scale=scale).state_noise_std
                    np.testing.assert_array_equal(scaled, base * scale)
                    if scale > 0:
                        np.testing.assert_allclose(scaled[:, JOINT_COLUMNS] / scaled[0, 0],
                                                   base[:, JOINT_COLUMNS] / base[0, 0], rtol=1e-14)
                    for split in ('train_sim', 'val_real', 'val_sim'):
                        self.assertIsNone(self.dataset(root, split, state_noise_uncertainty_scale=scale).state_noise_std)

    def test_invalid_and_unused_scale_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            for scale in (-.1, float('nan'), float('inf')):
                with self.subTest(scale=scale):
                    with self.assertRaisesRegex(ValueError, 'scale must be finite and non-negative'):
                        self.dataset(root, state_noise_uncertainty_scale=scale)
                    config = TrainConfig()
                    config.flow.state_noise_uncertainty_scale = scale
                    with self.assertRaisesRegex(ValueError, 'scale must be finite and non-negative'):
                        validate_train_config(config, root, root / 'parent.pt')
            config = TrainConfig()
            config.flow.state_noise_uncertainty_scale = .2
            with self.assertRaisesRegex(ValueError, 'scale requires'):
                validate_train_config(config, root, root / 'parent.pt')

    def test_missing_source_fails_instead_of_using_snr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            write_table(root / 'sigma.csv', [('episode_a', np.ones(12))])
            with self.assertRaisesRegex(ValueError, 'missing for episode_b.*no SNR fallback'):
                self.dataset(root)

    def test_missing_segment_source_identity_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            episode = next((root / 'train_real').iterdir())
            path = episode / 'episode_metadata.json'
            metadata = json.loads(path.read_text())
            del metadata['sequence_ik']['source_episode']
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'source_episode'):
                self.dataset(root)
            del metadata['sequence_ik']
            path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'source identity'):
                self.dataset(root)

    def test_duplicate_negative_nonfinite_empty_and_wrong_units_columns_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sigma.csv'
            cases = [
                [('episode_a', np.ones(12)), ('episode_a', np.ones(12))],
                [('episode_a', [-1.] + [1.] * 11)],
                [('episode_a', [float('nan')] + [1.] * 11)],
                [('episode_a', [float('inf')] + [1.] * 11)],
                [],
            ]
            for records in cases:
                write_table(path, records)
                with self.subTest(records=str(records)), self.assertRaises(ValueError):
                    load_uncertainty_csv(path)
            path.write_text('episode,left_joint1_variance\nepisode_a,1\n')
            with self.assertRaisesRegex(ValueError, 'missing columns'):
                load_uncertainty_csv(path)

    def test_uncertainty_excludes_snr_and_sim_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.fixture(root)
            for options in (dict(state_noise_snr=40), dict(state_noise_sim=True)):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'excludes SNR'):
                    self.dataset(root, **options)
            config = TrainConfig()
            config.flow.state_noise_uncertainty_path = str(root / 'sigma.csv')
            config.flow.state_noise_snr = 40
            with self.assertRaisesRegex(ValueError, 'uncertainty noise is real-only'):
                validate_train_config(config, root, root / 'parent.pt')

    def test_loader_wiring_uses_uncertainty_on_real_train_only(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); table = self.fixture(root)
            config = TrainConfig(cache_root=str(root), batch_size=2, num_workers=0, train_steps=1,
                                 mixture_preset='load_the_plates_into_the_dish_rack')
            config.flow.state_noise_uncertainty_path = str(table)
            config.flow.state_noise_uncertainty_scale = .20119797245498616
            scope = SimpleNamespace(rank=0, world=4)
            stats = {k: dict(mean=np.zeros(14), std=np.ones(14)) for k in ('state', 'actions')}
            _, datasets = build_train_loader(config, config.resolve_mixture(), stats, scope, 0, config.model)
            self.assertIsNotNone(datasets[0].state_noise_std)
            np.testing.assert_allclose(datasets[0].state_noise_std[0, JOINT_COLUMNS],
                                       np.deg2rad(np.arange(1, 13)) * config.flow.state_noise_uncertainty_scale)
            self.assertIsNone(datasets[1].state_noise_std)
            _, validation = build_val_loaders(config, config.resolve_mixture(), stats, scope, config.model)
            self.assertTrue(all(dataset.state_noise_std is None for _, dataset in validation))

    def test_versioned_table_matches_all_accepted_sequences_and_source_summary(self):
        path = ASSETS / 'real_sequence_medians_max30deg.csv'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         'afe42a0686996ea458f0fe11e4336e362a781eb1fee011e2dcac5b78dd443c78')
        table = load_uncertainty_csv(path)
        with gzip.open(REPO / 'scripts/dishrack_joint_retarget_calibrations.json.gz', 'rt') as stream:
            accepted = {r['episode'] for r in json.load(stream)['records'] if r['calibration_quality'] == 'accepted'}
        self.assertEqual(len(table), 1261)
        self.assertEqual(set(table), accepted)
        summary = json.loads((ASSETS / 'real_sequence_medians_max30deg.summary.json').read_text())
        values = np.rad2deg(np.stack(list(table.values())))
        for index, column in enumerate(STD_COLUMNS):
            name = column.removesuffix('_median_std_deg')
            self.assertAlmostEqual(np.median(values[:, index]), summary['ranges_deg'][name]['median'], places=12)


class UncertaintyLauncherTests(unittest.TestCase):
    def fixture(self, root):
        from test_original_cape_launcher import OriginalLauncherTests
        repo, cache, real, sim, env, capture = OriginalLauncherTests().fixture(root, False)
        (cache / 'calibrated_sim_setup.json').unlink()
        source = root / 'dishrack_original_1261'
        (root / 'original').rename(source)
        env.update(SOURCE_ROOT=str(source), STORAGE=str(root), WRIST_UNCERTAINTY_DATA_ROOT=str(cache))
        (repo / 'cache').mkdir()
        parent = repo / 'cache/abc_dit_xl_200k_model.pt'
        parent.write_bytes(b'fixture-parent')
        env['PRETRAINED_CKPT'] = str(parent)
        shutil.copyfile(REPO / 'train_cape_wrist_uncertainty.sh', repo / 'train_cape_wrist_uncertainty.sh')
        shutil.copytree(ASSETS, repo / 'assets/joint_uncertainty')
        (cache / 'camera_average.json').write_text(json.dumps(dict(
            reference_frame='top', camera_keys=['left', 'right'], rotation_mean='geodesic',
            top_from_average=np.eye(4).tolist())))
        return repo, cache, env, capture

    def test_actual_commands_only_change_noise_and_output_and_ignore_ablation_env(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, cache, env, capture = self.fixture(root)
            baseline = subprocess.run(['bash', str(repo / 'train_cape_wrist_noise.sh')], env=env, capture_output=True, text=True)
            self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
            args = json.loads(capture.read_text())['args']
            old = asdict(tyro.cli(TrainConfig, args=args[args.index('train.py')+1:]))
            before = (cache / 'camera_average.json').read_bytes()
            output = root / 'new_output'; output.mkdir()
            env.update(REAL_CACHE_ROOT='/wrong/real', SIM_CACHE_ROOT='/wrong/sim', SIM_STATE_NOISE='1',
                       TIMEOFFSET_CASE='both', BATCH_SIZE='90', MIXTURE_PRESET='bottles')
            result = subprocess.run(['bash', str(repo / 'train_cape_wrist_uncertainty.sh'), '--run', str(output)],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = json.loads(capture.read_text())['args']
            config = tyro.cli(TrainConfig, args=args[args.index('train.py')+1:])
            validate_train_config(config, Path(config.cache_root), Path(config.pretrained_ckpt_name))
            new = asdict(config)
            def flatten(value, prefix=''):
                out = {}
                for key, item in value.items():
                    name = prefix + key
                    out.update(flatten(item, name + '.') if isinstance(item, dict) else {name: item})
                return out
            a, b = flatten(old), flatten(new)
            self.assertEqual({k for k in a if a[k] != b[k]},
                             {'output_dir', 'flow.state_noise_snr', 'flow.state_noise_uncertainty_path',
                              'flow.state_noise_uncertainty_scale'})
            self.assertEqual(config.flow.state_noise_uncertainty_scale, .20119797245498616)
            self.assertEqual(config.batch_size * 4, 352)
            self.assertEqual(config.train_steps, 100000)
            self.assertTrue(config.load_pretrained)
            self.assertIsNone(config.resume_from)
            self.assertFalse(config.flow.state_noise_sim)
            self.assertEqual((cache / 'camera_average.json').read_bytes(), before)
            self.assertIn('keeping existing camera', result.stdout.lower())
            self.assertNotIn('40 dB', result.stdout)
            self.assertEqual((output / 'exit_code').read_text().strip(), '0')

    def test_custom_scale_reaches_actual_torchrun_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, cache, env, capture = self.fixture(root)
            env['WRIST_UNCERTAINTY_SCALE'] = '0.5'
            output = root / 'half_output'; output.mkdir()
            result = subprocess.run(['bash', str(repo / 'train_cape_wrist_uncertainty.sh'), '--run', str(output)],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = json.loads(capture.read_text())['args']
            config = tyro.cli(TrainConfig, args=args[args.index('train.py')+1:])
            self.assertEqual(config.flow.state_noise_uncertainty_scale, .5)
            self.assertIsNone(config.flow.state_noise_snr)
            self.assertFalse(config.flow.state_noise_sim)

    def test_detached_failure_survives_submission_and_records_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, cache, env, capture = self.fixture(root)
            (repo / 'train_cape_wrist_noise.sh').write_text('echo deliberate-uncertainty-failure\nexit 23\n')
            output_base = root / 'outputs'
            env['WRIST_UNCERTAINTY_OUTPUT_BASE'] = str(output_base)
            result = subprocess.run(['bash', str(repo / 'train_cape_wrist_uncertainty.sh')], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = next(output_base.glob('dit_*'))
            deadline = time.monotonic() + 20
            while not (output / 'exit_code').exists() and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertEqual((output / 'exit_code').read_text().strip(), '23', (output / 'train.log').read_text())
            self.assertIn('deliberate-uncertainty-failure', (output / 'train.log').read_text())

    def test_real_terminal_ctrl_c_and_close_leave_training_session_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, cache, env, capture = self.fixture(root)
            heartbeat = root / 'heartbeat'
            worker = root / 'worker.py'
            worker.write_text('''import signal,sys,time
from pathlib import Path
signal.signal(signal.SIGINT,signal.default_int_handler)
signal.signal(signal.SIGHUP,signal.default_int_handler)
signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
for index in range(400):
    Path(sys.argv[1]).write_text(str(index))
    print('UNCERTAINTY_WORKER',index,flush=True)
    time.sleep(.05)
''')
            (repo / 'train_cape_wrist_noise.sh').write_text('exec ' + shlex.join([sys.executable, str(worker), str(heartbeat)]) + '\n')
            output_base = root / 'outputs'
            env.update(WRIST_UNCERTAINTY_OUTPUT_BASE=str(output_base), PS1='ABC_TEST_PROMPT> ', PROMPT_COMMAND='')
            child, master = pty.fork()
            if child == 0:
                os.execvpe('bash', ['bash', '--noprofile', '--norc', '-i'], env)
            job = None
            try:
                command = ("bash <<'UNCERTAINTY_SESSION_TEST'\n"
                           + shlex.join(['bash', str(repo / 'train_cape_wrist_uncertainty.sh')]) + '\n'
                           + 'tail -n 1 -f ' + shlex.quote(str(output_base)) + '/dit_*/train.log\n'
                           + 'UNCERTAINTY_SESSION_TEST\n')
                os.write(master, command.encode())
                text = ''; deadline = time.monotonic() + 20
                while time.monotonic() < deadline and 'UNCERTAINTY_WORKER' not in text:
                    ready, _, _ = select.select([master], [], [], .1)
                    if ready:
                        text += os.read(master, 65536).decode(errors='replace')
                self.assertIn('UNCERTAINTY_WORKER', text, text)
                output = next(output_base.glob('dit_*'))
                job = int((output / 'pid').read_text())
                self.assertEqual(os.getpgid(job), job)
                self.assertEqual(os.getsid(job), job)
                self.assertNotEqual(os.tcgetpgrp(master), job)
                before = int(heartbeat.read_text())
                os.write(master, b'\x03')
                time.sleep(.3)
                self.assertGreater(int(heartbeat.read_text()), before)
                self.assertFalse((output / 'exit_code').exists())
                before = int(heartbeat.read_text())
                os.close(master); master = None
                time.sleep(.3)
                self.assertGreater(int(heartbeat.read_text()), before)
                self.assertFalse((output / 'exit_code').exists())
            finally:
                if master is not None:
                    os.close(master)
                for pid in (job, child):
                    if pid is None:
                        continue
                    try:
                        group = os.getpgid(pid)
                        if group != os.getpgrp():
                            os.killpg(group, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    os.waitpid(child, 0)
                except ChildProcessError:
                    pass


if __name__ == '__main__':
    unittest.main()
