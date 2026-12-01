"""Prepare paired wrist-CaPE experiments; only the action time query differs.

Local: align -> solve -> pack. Server: export -> cameras. Training is separate.
Both cases use state(grid_time + calibrated_offset). Actions use either that
same shifted time (both), or grid_time (state_only). The original official 30 Hz
grid and RGB selection are retained. Filtering intersects both cases before exporting.
The official_causal variant selects original messages after shifting their clocks;
the legacy cubic variant remains available for the earlier experiment.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline

from abc_minimal.export_mcap import ACTION_TOPICS, CAMERAS, STATE_TOPICS, TICK_NS, floor_indices
from scripts.export_sequence_ik import kept_intervals, load_solution, save_json, select_frames
from scripts.prepare_state_sources import read_mcap_streams


ROOT = Path(__file__).resolve().parents[1]
CASES = ('both', 'state_only')
TIME_BASIS = 'official_30hz_grid'
STREAMS = {'states': ('states', 'states'), 'actions_both': ('actions', 'actions_shifted'),
           'actions_state_only': ('actions', 'actions_unshifted')}
FILTERS = dict(position_tolerance_mm=.1, rotation_tolerance_deg=.1,
               jump_threshold_deg=30., chunk_length=30)
SAMPLING_METHODS = ('cubic', 'official_causal')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def sample_topic(rows, query_ns, offset, gripper=False):
    timestamps = np.array([row[0] for row in rows], dtype=np.int64)
    positions = np.asarray([row[1] for row in rows], dtype=np.float64)
    keep = np.r_[np.diff(timestamps) != 0, True]
    timestamps, positions = timestamps[keep], positions[keep]
    seconds = (timestamps - timestamps[0]) / 1e9
    query = (query_ns - timestamps[0]) / 1e9 + offset
    valid = (query >= seconds[0]) & (query <= seconds[-1])
    values = CubicSpline(seconds, positions, axis=0, extrapolate=False)(np.clip(query, seconds[0], seconds[-1]))
    # Match calibration's gripper handling. Out-of-coverage rows are discarded
    # by the shared validity mask, rather than trained as endpoint holds.
    return np.clip(values, 0., 1.) if gripper else values, valid


def sample_topic_causal(rows, query_ns, offset):
    """Use the official latest-message rule, with no interpolation or clipping.

    Shifting each raw timestamp t to t-offset is equivalent to selecting t <=
    grid+offset. Integer timestamps require floor(offset*1e9), including negative
    fractional-nanosecond offsets; never convert absolute epoch times to float.
    """
    timestamps = np.asarray([row[0] for row in rows], dtype=np.int64)
    if not len(timestamps) or np.any(np.diff(timestamps) < 0) or not np.isfinite(offset):
        raise ValueError('Causal sampling requires sorted nonempty timestamps and a finite offset')
    query = np.asarray(query_ns, dtype=np.int64) + int(np.floor(offset * 1e9))
    indices = floor_indices(timestamps, query)
    valid = (query >= timestamps[0]) & (query <= timestamps[-1])
    values = np.asarray([row[1] for row in rows], dtype=np.float64)[indices]
    return values, valid, timestamps[indices]


def verify_sampling(args, settings):
    sampling = getattr(args, 'sampling', 'cubic')
    if settings.get('sampling_method', 'cubic') != sampling:
        raise ValueError('Sampling method differs from the prepared experiment; use its matching launcher')
    return sampling


def align_one(job):
    record, args = job
    episode = record['episode']
    output = args.work_dir / 'sources/real/sources' / f'real_{episode}.npz'
    raw = args.raw_root / record['source_mcap_relative']
    info = raw.stat()
    signature = hashlib.sha256(json.dumps([record, str(raw), info.st_size, info.st_mtime_ns,
                                          digest(__file__), digest(ROOT / 'scripts/prepare_state_sources.py'),
                                          getattr(args, 'sampling', 'cubic')],
                                         sort_keys=True).encode()).hexdigest()
    report_path = output.with_suffix('.json')
    if report_path.is_file() and output.is_file():
        previous = json.loads(report_path.read_text())
        if previous['signature'] != signature:
            raise ValueError(f'Alignment inputs changed: {episode}; use a new work directory')
        return previous
    scalars, cameras = read_mcap_streams(raw)
    top = record['cameras']['top']['camera_topic']
    expected_top = ('/top-left-camera' if hashlib.sha1(episode.encode()).digest()[0] % 2 == 0
                    else '/top-right-camera') if '/top-left-camera' in cameras and '/top-right-camera' in cameras else '/top-camera'
    if top != expected_top:
        raise ValueError(f'Calibration and official export select different top cameras: {episode}')
    clocks = [cameras[top], *[cameras[topic] for _, topic in CAMERAS]]
    clocks += [[row[0] for row in rows] for rows in scalars.values()]
    t0 = max(clock[0] for clock in clocks)
    ticks = np.arange(t0 + TICK_NS, min(clock[-1] for clock in clocks) + 1, TICK_NS, dtype=np.int64)
    top_times = np.asarray(cameras[top], dtype=np.int64)
    image_times = top_times[floor_indices(top_times, ticks)]
    # Prove the reconstructed clock matches the original sources used by the
    # previous double-arm IK experiment, before adding either timing hypothesis.
    original = np.concatenate([np.asarray([row[1] for row in scalars[topic]])[
        floor_indices(np.asarray([row[0] for row in scalars[topic]], dtype=np.int64), ticks)]
        for topic, _ in STATE_TOPICS + ACTION_TOPICS], axis=1)
    for root, stream, begin in ((args.state_sources, 'states', 0), (args.action_sources, 'actions', 14)):
        with np.load(root / 'real/sources' / f'real_{episode}.npz') as saved:
            np.testing.assert_array_equal(original[:, begin:begin + 14], saved[stream])
    offset = float(record['time_offset']['seconds'])
    sampling = getattr(args, 'sampling', 'cubic')
    arrays, source_timestamps, valid_time = {}, {}, np.ones(len(ticks), dtype=bool)
    for key, topics, delta in (('states', STATE_TOPICS, offset),
                                ('actions_shifted', ACTION_TOPICS, offset),
                                ('actions_unshifted', ACTION_TOPICS, 0.)):
        columns, selected_times = [], []
        for topic, _ in topics:
            if sampling == 'official_causal':
                values, valid, selected = sample_topic_causal(scalars[topic], ticks, delta)
                selected_times.append(selected)
                if np.any(selected[valid] > ticks[valid] + int(np.floor(delta * 1e9))):
                    raise ValueError(f'Causal sample uses a future message: {episode}/{topic}')
            else:
                values, valid = sample_topic(scalars[topic], ticks, delta, '-ee-' in topic)
            columns.append(values)
            valid_time &= valid
        arrays[key] = np.concatenate(columns, axis=1)
        if selected_times:
            source_timestamps[key + '_source_timestamps_ns'] = np.stack(selected_times, axis=1)
    if sampling == 'official_causal':
        # In state_only the physical action input must match the previous export
        # exactly, including grippers, before the unchanged three-stage IK.
        np.testing.assert_array_equal(arrays['actions_unshifted'], original[:, 14:])
        source_timestamps.update(sampling_method=sampling, offset_ns=int(np.floor(offset * 1e9)))
    save_arrays(output, **arrays, grid_timestamps_ns=ticks, top_camera_timestamps_ns=image_times,
                frame_indices=np.arange(len(ticks)), valid_time=valid_time,
                offset_seconds=offset, t0_ns=t0, tick_ns=TICK_NS, time_basis=TIME_BASIS,
                **source_timestamps)
    report = dict(status='complete', episode=episode, split=record['split'] + '_real',
                  frames=len(ticks), valid_timing_frames=int(valid_time.sum()), offset_seconds=offset,
                  signature=signature, official_clock_verified=True, time_basis=TIME_BASIS)
    if sampling == 'official_causal':
        report.update(sampling_method=sampling, unshifted_actions_match_official=True,
                      causal_source_timestamps_verified=True)
    save_json(report_path, report)
    return report


def align(args):
    with gzip.open(args.calibration_path, 'rt') as stream:
        records = sorted(json.load(stream)['records'], key=lambda r: r['episode'])
    if args.episodes:
        records = [r for r in records if r['episode'] in args.episodes]
    if not records or (not args.episodes and len(records) != 1261):
        raise ValueError('Expected 1261 accepted real sequences, or an explicit pilot selection')
    settings = dict(schema_version=1, scope='pilot' if args.episodes else 'full',
                    calibration_sha256=digest(args.calibration_path),
                    episodes=[dict(episode=r['episode'], split=r['split'] + '_real',
                                   calibration=dict(base_poses=r['base_pose']['base_poses'],
                                     left_base_to_camera=r['cameras']['top']['T_camera_from_reference'])) for r in records],
                    filters=FILTERS, interpolation='CubicSpline, matching calibration',
                    time_basis=TIME_BASIS, state_action_clock='t0 + (k+1) * 33333333 ns',
                    rgb_selection='Unchanged official causal selection on that same 30 Hz grid',
                    cases=dict(both='state(g+offset), action(g+offset)', state_only='state(g+offset), action(g)'),
                    source_clip_margin_deg=10., target_bases='XML default; both arms retargeted')
    if args.sampling == 'official_causal':
        settings.update(schema_version=2, sampling_method=args.sampling, interpolation='none',
                        sampling_rule='latest original message at or before grid + offset',
                        offset_nanoseconds='floor(offset_seconds * 1e9)',
                        gripper_handling='original selected values; no interpolation or clipping')
    path = args.work_dir / 'settings.json'
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError('Existing experiment settings differ; use a new work directory')
    save_json(path, settings)
    started, reports = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(align_one, (record, args)) for record in records]):
            report = future.result()
            reports.append(report)
            save_json(args.work_dir / 'alignment_summary.json', dict(
                status='running', completed=len(reports), selected=len(records),
                frames=sum(r['frames'] for r in reports), seconds=time.monotonic() - started))
            print(f"Aligned {len(reports)}/{len(records)}: {report['episode']}", flush=True)
    save_json(args.work_dir / 'alignment_summary.json', dict(status='complete', selected=len(records),
              completed=len(reports), frames=sum(r['frames'] for r in reports), episodes=reports))


def initialize_dp(config, output, grid_index):
    from abc_minimal.eef_pose_grid_gpu import GPUEEFPoseGrid
    from scripts import batch_ceres_ik as dp
    dp.initialize(config, output)
    dp.GRID = GPUEEFPoseGrid(config['grid'], index_source=grid_index)


def prepare_dp(record):
    from scripts import batch_ceres_ik as dp
    directory = dp.OUTPUT / 'real' / record['key']
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / 'result.json').is_file():
        dp.prepare(record, directory)
        with np.load(directory / 'input.npz') as saved:
            arrays = {key: saved[key] for key in saved.files}
        with np.load(record['source']) as saved:
            arrays['valid_mask'] &= saved['valid_time'][:, None]
        save_arrays(directory / 'input.npz', **arrays)
    return dp.run_episode(record)


def run(args, command, label):
    log = args.work_dir / 'logs' / (label.replace('/', '_') + '.log')
    log.parent.mkdir(exist_ok=True)
    print(f'Running {label}; log={log}', flush=True)
    save_json(args.work_dir / 'runtime.json', dict(status='running', stage=label, log=str(log), updated=time.time()))
    with log.open('a') as stream:
        subprocess.run(list(map(str, command)), cwd=ROOT, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)


def reuse_original_action_results(args, jobs, bases):
    """Reuse whole, identical official action sequences, never time-shift IK outputs."""
    previous = getattr(args, 'reuse_action_results', None)
    if previous is None:
        return {}
    if getattr(args, 'sampling', 'cubic') != 'official_causal':
        raise ValueError('Original action IK can only be reused by the official_causal state_only case')
    from scripts import batch_ceres_ik as dp
    from scripts.optimize_dp_sequences import WEIGHTS

    summary = json.loads((previous / 'summary.json').read_text())
    configs = [json.loads((directory / 'config.json').read_text())
               for directory in (previous, previous.parent / 'ceres')]
    for config in configs:
        if (config['base_mode'] != 'xml' or config['input_stream'] != 'actions'
                or config['weights'] != WEIGHTS or config['maxiter'] != 500
                or config['model_sha256'] != digest(ROOT / 'abc_sim/models/yam_dishrack_base.xml')):
            raise ValueError('Previous action IK uses different model, target bases or solver settings')
    if configs[0]['joint_limit_margin_deg'] != 15.:
        raise ValueError('Previous final action IK does not use XML +15 degree bounds')
    reports = {report['episode']: report for report in summary['episodes'] if report['status'] == 'complete'}
    dp.initialize(dict(grid=str(args.grid), source_hashes={}, input_stream='actions',
                       source_stream='actions_unshifted', target_camera_from_base=bases.tolist()),
                  str(args.work_dir))
    reused, audit = {}, []
    for index, job in enumerate(jobs, 1):
        path = previous / 'real' / job['key'] / 'trajectory.npz'
        try:
            with np.load(job['source']) as source:
                if str(source['sampling_method']) != 'official_causal' or not source['valid_time'].all():
                    raise ValueError('Different sampling or valid timing boundaries')
            clipped, targets, _ = dp.clipped_targets(job)
            with np.load(path) as old:
                if str(old['base_mode']) != 'xml' or str(old['solver']) != 'trust-constr':
                    raise ValueError('Not a final XML-base three-stage result')
                np.testing.assert_array_equal(old['frame_indices'], np.arange(len(clipped)))
                np.testing.assert_array_equal(old['actions'], clipped)
                np.testing.assert_allclose(old['camera_from_base'], bases, rtol=0, atol=1e-12)
                np.testing.assert_allclose(old['targets_camera'], targets, rtol=0, atol=1e-12)
                for key, value in WEIGHTS.items():
                    if float(old[key]) != value:
                        raise ValueError(f'Different solver weight: {key}')
            report = dict(reports[job['key']], reused=True, reuse_source=str(path))
            source_hash = digest(path)
            target = solution(args.work_dir, 'actions_state_only', job['key'].removeprefix('real_'))
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if digest(target) != source_hash:
                    raise ValueError('Existing reused action result changed')
            else:
                temporary = target.with_suffix('.npz.tmp')
                try:
                    os.link(path, temporary)
                except OSError:
                    shutil.copyfile(path, temporary)
                temporary.replace(target)
            save_json(target.parent / 'result.json', report)
            reused[job['key']] = report
            entry = dict(episode=job['key'], status='reused', source=str(path), sha256=source_hash)
        except (AssertionError, KeyError, ValueError, OSError) as error:
            entry = dict(episode=job['key'], status='requires_ik', reason=str(error)[:600])
        audit.append(entry)
        if index % 100 == 0 or index == len(jobs):
            print(f'Checked reusable action IK {index}/{len(jobs)}; matched={len(reused)}', flush=True)
    save_json(args.work_dir / 'reused_action_results.json', dict(
        status='complete', source=str(previous), selected=len(jobs), reused=len(reused),
        requires_ik=len(jobs) - len(reused),
        criterion='Identical complete clipped actions and frame indices; matching calibrated FK targets, XML bases, model and solver weights; all timing rows valid',
        episodes=audit))
    return reused


def solve(args):
    from abc_minimal.camera_geometry import pose, state_fk
    from scripts import batch_ceres_ik as dp
    from scripts.optimize_dp_sequences import WEIGHTS
    settings = json.loads((args.work_dir / 'settings.json').read_text())
    sampling = verify_sampling(args, settings)
    if settings.get('time_basis') != TIME_BASIS:
        raise ValueError('Prepare aligned sources on the official 30 Hz grid before solving IK')
    alignment = json.loads((args.work_dir / 'alignment_summary.json').read_text())
    if alignment['status'] != 'complete' or alignment['completed'] != len(settings['episodes']):
        raise ValueError('Finish alignment before solving IK')
    fk = state_fk(str(ROOT / 'abc_sim/models/yam_dishrack_base.xml'))
    fk.update(np.zeros(14))
    world_from_camera = pose(fk.data.camera('top'))
    world_from_camera[:3, :3] @= np.diag([1., -1., -1.])
    bases = np.stack([np.linalg.inv(world_from_camera) @ pose(fk.data.body(side + '_arm')) for side in ('left', 'right')])
    jobs = [dict(key='real_' + row['episode'], kind='real', calibration=row['calibration'],
                 source=str(args.work_dir / 'sources/real/sources' / ('real_' + row['episode'] + '.npz')))
            for row in settings['episodes']]
    reused_actions = reuse_original_action_results(args, jobs, bases)
    source_files = ('scripts/prepare_timeoffset_experiments.py', 'scripts/batch_ceres_ik.py',
                    'scripts/ceres_sequence_ik.py', 'scripts/scipy_ik.py',
                    'abc_minimal/grid_dp.py', 'abc_minimal/eef_pose_grid_gpu.py', 'scripts/yam_reachability.py')
    for name, (stream, source_stream) in STREAMS.items():
        reused = reused_actions if name == 'actions_state_only' else {}
        pending_jobs = [job for job in jobs if job['key'] not in reused]
        output = args.work_dir / name / 'dp'
        output.mkdir(parents=True, exist_ok=True)
        (output / 'active').mkdir(exist_ok=True)
        config = dict(grid=str(args.grid), grid_index=str(args.grid_index),
                      grid_metadata_sha256=digest(args.grid / 'metadata.json'),
                      source_hashes={p: digest(ROOT / p) for p in source_files},
                      prepare_only=True, input_stream=stream, source_stream=source_stream,
                      target_camera_from_base=bases.tolist(), base_mode='xml',
                      timing_mode=('official_causal_at_official_30hz_grid_' if sampling == 'official_causal'
                                   else 'cubic_at_official_30hz_grid_') + source_stream,
                      sources_sha256=hashlib.sha256(json.dumps([
                          (r['key'], digest(r['source'])) for r in jobs]).encode()).hexdigest())
        path = output / 'config.json'
        if path.is_file() and json.loads(path.read_text()) != config:
            raise ValueError(f'Changed DP configuration: {output}')
        save_json(path, config)
        reports, started = [], time.monotonic()
        with ProcessPoolExecutor(max_workers=getattr(args, 'dp_workers', None) or args.workers,
                                 mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize_dp, initargs=(config, str(output), args.grid_index)) as pool:
            for future in as_completed([pool.submit(prepare_dp, job) for job in pending_jobs]):
                report = future.result()
                reports.append(report)
                dp.publish(output, reports, len(pending_jobs), started, 'running')
                print(f"{name} DP {len(reports)}/{len(pending_jobs)}: {report['status']}", flush=True)
        status = dp.publish(output, reports, len(pending_jobs), started, 'complete')
        save_json(output / 'summary.json', dict(**status, episodes=reports))
        if status['failed']:
            raise RuntimeError(f'DP failed: {output}')
        for stage in ('ceres', 'equality_margin15'):
            destination = args.work_dir / name / stage
            destination.mkdir(exist_ok=True)
            (destination / 'active').mkdir(exist_ok=True)
            source = output if stage == 'ceres' else args.work_dir / name / 'ceres'
            modules = ['scripts/ceres_sequence_ik.py', 'scripts/scipy_ik.py'] + (
                ['scripts/optimize_dp_sequences.py'] if stage == 'ceres' else
                ['scripts/refine_ceres_sequences.py', 'scripts/trust_constr_sequence_ik.py'])
            model = ROOT / 'abc_sim/models/yam_dishrack_base.xml'
            config = dict(source=str(source), output=str(destination), input_stream=stream, base_mode='xml',
                          model=str(model), model_sha256=digest(model), weights=WEIGHTS, maxiter=500,
                          first_joint_radius_rad=.2, joint_limit_margin_deg=15.,
                          source_hashes={str(ROOT / p): digest(ROOT / p) for p in modules})
            path = destination / 'config.json'
            if path.is_file() and json.loads(path.read_text()) != config:
                raise ValueError(f'Changed solver configuration: {destination}')
            save_json(path, config)
            if stage == 'ceres':
                command = ['scripts.optimize_dp_sequences', '--source', source, '--output', destination]
            else:
                previous = json.loads((source / 'summary.json').read_text())
                equality_jobs = []
                for report in previous['episodes']:
                    path = source / report['kind'] / report['episode'] / 'trajectory.npz'
                    equality_jobs.append(dict(kind=report['kind'], key=report['episode'], frames=report['frames'],
                                              input=str(path), input_sha256=digest(path)))
                save_json(destination / 'jobs.json', equality_jobs)
                command = ['scripts.refine_ceres_sequences', '--output', destination]
            run(args, [sys.executable, '-m', *command, '--workers',
                       (getattr(args, 'ceres_workers', None) or args.workers) if stage == 'ceres'
                       else args.equality_workers], name + '/' + stage)
            summary = json.loads((destination / 'summary.json').read_text())
            if summary['completed'] != len(pending_jobs) or summary['failed']:
                raise RuntimeError(f'Incomplete IK: {destination}')
        if reused:
            from scripts import refine_ceres_sequences as refine
            refine.initialize(config, str(destination))
            combined = [*reused.values(), *summary['episodes']]
            progress = refine.publish(combined, len(jobs), started, 'complete')
            save_json(destination / 'summary.json', dict(**progress, episodes=combined, reused_sequences=len(reused)))
    write_common_intervals(args.work_dir)


def solution(work, name, episode):
    return work / name / 'equality_margin15/real' / ('real_' + episode) / 'trajectory.npz'


def intersect_intervals(valid_time, variants, chunk_length=30):
    keep, blocked = np.array(valid_time, copy=True), np.zeros(max(0, len(valid_time) - 1), dtype=bool)
    for intervals in variants:
        available = np.zeros(len(keep), dtype=bool)
        for begin, end in intervals:
            available[begin:end] = True
            if end < len(keep):
                blocked[end - 1] = True
        keep &= available
    return kept_intervals(keep, blocked, chunk_length)


def write_common_intervals(work):
    settings = json.loads((work / 'settings.json').read_text())
    intervals = {}
    for row in settings['episodes']:
        episode = row['episode']
        state = load_solution(solution(work, 'states', episode), 'states', 'xml')
        variants = []
        for case in CASES:
            action = load_solution(solution(work, 'actions_' + case, episode), 'actions', 'xml')
            variants.append(select_frames(state, action, SimpleNamespace(**FILTERS))[1])
        with np.load(work / 'sources/real/sources' / ('real_' + episode + '.npz')) as saved:
            intervals['real_' + episode] = intersect_intervals(saved['valid_time'], variants)
    save_json(work / 'common_intervals.json', dict(status='complete', filters=FILTERS, intervals=intervals,
              usable_real_chunks=sum(b - a - 29 for values in intervals.values() for a, b in values)))


def attach_rgb(args, settings, case):
    sampling = verify_sampling(args, settings)
    root = args.work_dir / 'aligned' / case
    legacy_rgb_metadata = 0
    for row in settings['episodes']:
        source = args.source_root / row['split'] / row['episode']
        metadata = json.loads((source / 'episode_metadata.json').read_text())
        if metadata.get('sequence_ik') or metadata.get('joint_conversion') or metadata['alignment'] != 'fixed_clock_30hz_causal':
            raise ValueError(f'Expected original official RGB/state export: {source}')
        with np.load(args.work_dir / 'sources/real/sources' / ('real_' + row['episode'] + '.npz')) as saved:
            # Older official exports saved the fixed clock, but not the selected
            # top-image timestamps. Those timestamps never set our query clock.
            if 'top_camera_timestamps_ns' in metadata:
                np.testing.assert_array_equal(metadata['top_camera_timestamps_ns'], saved['top_camera_timestamps_ns'])
            else:
                legacy_rgb_metadata += 1
            expected_grid = metadata['t0_ns'] + (np.arange(metadata['num_steps'], dtype=np.int64) + 1) * metadata['tick_ns']
            np.testing.assert_array_equal(saved['grid_timestamps_ns'], expected_grid)
            if (str(saved['time_basis']) != TIME_BASIS or int(saved['tick_ns']) != metadata['tick_ns']
                    or int(saved['t0_ns']) != metadata['t0_ns'] or len(saved['states']) != metadata['num_steps']):
                raise ValueError(f'Official frame clock differs: {source}')
            if (source / 'states_actions.bin').stat().st_size != metadata['num_steps'] * 28 * 8:
                raise ValueError(f'Original state/action row count differs from the official clock: {source}')
            rows = np.concatenate((saved['states'], saved['actions_shifted' if case == 'both' else 'actions_unshifted']), axis=1)
            offset = float(saved['offset_seconds'])
            if sampling == 'official_causal':
                if str(saved['sampling_method']) != sampling:
                    raise ValueError(f'Expected non-interpolated aligned sources: {row["episode"]}')
                if case == 'state_only':
                    original = np.memmap(source / 'states_actions.bin', mode='r', dtype=np.float64).reshape(-1, 28)
                    np.testing.assert_array_equal(rows[:, 14:], original[:, 14:])
        destination = root / row['split'] / row['episode']
        destination.mkdir(parents=True, exist_ok=True)
        binary = destination / 'states_actions.bin'
        if binary.exists():
            np.testing.assert_array_equal(np.fromfile(binary, dtype=np.float64).reshape(-1, 28), rows)
        else:
            temporary = binary.with_suffix('.bin.tmp')
            rows.tofile(temporary)
            temporary.replace(binary)
        metadata['alignment'] = 'fixed_clock_30hz_cubic_timeoffset'
        metadata['time_alignment'] = dict(case=case, state_offset_s=offset,
                                          action_offset_s=offset if case == 'both' else 0.,
                                          interpolation='CubicSpline', time_basis=TIME_BASIS,
                                          image_frame_indices='unchanged')
        if sampling == 'official_causal':
            metadata['alignment'] = 'fixed_clock_30hz_causal_timeoffset'
            metadata['time_alignment'].update(interpolation='none', sampling_method=sampling,
                                               sampling_rule=settings['sampling_rule'])
        metadata_path = destination / 'episode_metadata.json'
        if metadata_path.exists():
            if json.loads(metadata_path.read_text()) != metadata:
                raise ValueError(f'Aligned source metadata changed: {destination}')
        else:
            save_json(metadata_path, metadata)
        for name in ('combined_camera-images-rgb.mp4', 'subtasks.json', 'operator.json'):
            target = destination / name
            if (source / name).is_file() and not target.exists():
                target.symlink_to((source / name).resolve())
            elif target.exists() and target.resolve() != (source / name).resolve():
                raise ValueError(f'Aligned RGB/prompt link changed: {target}')
    if legacy_rgb_metadata:
        print(f'{case}: verified official 30 Hz clock and state/action row counts for '
              f'{legacy_rgb_metadata} legacy episodes without per-image timestamp metadata', flush=True)
    return root


def export(args):
    from scripts.convert_right_anchor import link_sim
    settings = json.loads((args.work_dir / 'settings.json').read_text())
    sampling = verify_sampling(args, settings)
    if settings.get('time_basis') != TIME_BASIS:
        raise ValueError('Expected IK inputs prepared on the official 30 Hz grid')
    common = args.work_dir / 'common_intervals.json'
    if not common.is_file():
        raise ValueError('Solve both action variants and create their common intervals first')
    for case in CASES:
        aligned = attach_rgb(args, settings, case)
        output = args.output / case
        command = [sys.executable, '-m', 'scripts.export_sequence_ik', '--source-root', aligned,
                   '--state-results', args.work_dir / 'states/equality_margin15',
                   '--action-results', args.work_dir / ('actions_' + case) / 'equality_margin15',
                   '--output', output, '--base-mode', 'xml', '--intervals', common, '--workers', args.workers]
        if case == 'state_only':
            command += ['--reuse-videos-from', args.output / 'both']
        run(args, command, 'export_' + case)
        sim_count = link_sim(args.source_root, output) if settings['scope'] == 'full' else 0
        if settings['scope'] == 'full' and sim_count != 3253:
            raise ValueError(f'Expected original 3253 sim sequences; found {sim_count}')
        summary = json.loads((output / 'summary.json').read_text())
        if summary['failed'] or summary['selected'] != len(settings['episodes']):
            raise ValueError(f'Incomplete real export: {output}')
        for split in ('train_sim', 'val_sim'):
            for episode in (output / split).glob('episode_*'):
                n = (episode / 'states_actions.bin').stat().st_size // (28 * 8)
                for field, value in dict(frames=n, retained_frames=n, original_chunks=n-29,
                                         usable_chunks=n-29, segments=1).items():
                    summary['totals'][field] += value
        summary.update(base_mode='xml', sim_handling='original')
        summary['totals']['usable_chunk_percent'] = 100 * summary['totals']['usable_chunks'] / summary['totals']['original_chunks']
        save_json(output / 'summary.json', summary)
        stats = args.source_root / 'norm_stats.json'
        if stats.is_file():
            shutil.copyfile(stats, output / stats.name)
        marker = dict(status='exported', scope=settings['scope'], case=case,
                  common_intervals_sha256=digest(common), calibration_sha256=settings['calibration_sha256'],
                  time_basis=TIME_BASIS,
                  usable_chunks=summary['totals']['usable_chunks'], real_sequences=len(settings['episodes']), sim_sequences=sim_count)
        if sampling == 'official_causal':
            marker.update(sampling_method=sampling, interpolation='none', unshifted_actions_match_official=True)
        save_json(output / 'timeoffset_experiment.json', marker)


def cameras(args):
    a, b = args.output / 'both', args.output / 'state_only'
    settings = json.loads((args.work_dir / 'settings.json').read_text())
    sampling = verify_sampling(args, settings)
    markers = [json.loads((root / 'timeoffset_experiment.json').read_text()) for root in (a, b)]
    if any(marker.get('time_basis') != TIME_BASIS for marker in markers):
        raise ValueError('Both camera preparations must use the official 30 Hz state grid')
    if any(marker.get('sampling_method', 'cubic') != sampling for marker in markers):
        raise ValueError('Camera inputs use a different temporal sampling method')
    if markers[0]['calibration_sha256'] != digest(args.calibration_path):
        raise ValueError('Camera calibration differs from the timing/IK calibration')
    if any(markers[0][key] != markers[1][key] for key in ('common_intervals_sha256', 'usable_chunks', 'scope')):
        raise ValueError('The paired exports differ')
    run(args, [sys.executable, '-m', 'scripts.prepare_camera_parameters', a,
               '--calibration-path', args.calibration_path, '--model-dir', args.model_dir,
               '--reference-frame', 'top', '--source-root', args.work_dir / 'aligned/both',
               '--workers', args.workers, '--overwrite'], 'cameras_both')
    # State FK and image frames are identical. Copy these exact camera sidecars
    # instead of recomputing the same poses for the second hypothesis.
    for split in ('train_real', 'val_real', 'train_sim', 'val_sim'):
        episodes = sorted((a / split).glob('episode_*'))
        if {p.name for p in episodes} != {p.name for p in (b / split).glob('episode_*')}:
            raise ValueError(f'Paired episode membership differs: {split}')
        for source in episodes:
            target = b / split / source.name
            x = np.memmap(source / 'states_actions.bin', mode='r', dtype=np.float64).reshape(-1, 28)
            y = np.memmap(target / 'states_actions.bin', mode='r', dtype=np.float64).reshape(-1, 28)
            np.testing.assert_array_equal(x[:, :14], y[:, :14])
            if (source / 'combined_camera-images-rgb.mp4').resolve() != (target / 'combined_camera-images-rgb.mp4').resolve():
                raise ValueError(f'Paired RGB files differ: {target}')
            for name in ('camera_parameters.json', 'camera_parameters.npy', 'camera_directions.npy'):
                shutil.copyfile(source / name, target / name)
    average = args.output / 'camera_average.json'
    run(args, [sys.executable, '-m', 'scripts.average_camera_pose', a / 'train_real', a / 'train_sim',
               '--real-frames', '100000', '--sim-frames', '25000', '--seed', '0', '--output', average], 'camera_average')
    for root, marker in zip((a, b), markers):
        shutil.copyfile(average, root / average.name)
        marker.update(status='complete', camera_average_sha256=digest(average),
                      paired_state_and_rgb_verified=True, camera_reference_frame='top_average',
                      cape_camera_keys=['left', 'right'])
        save_json(root / 'timeoffset_experiment.json', marker)


def pack(args):
    settings = json.loads((args.work_dir / 'settings.json').read_text())
    sampling = verify_sampling(args, settings)
    if settings['scope'] != 'full':
        raise ValueError('A pilot cannot be packed as the full training experiment')
    paths = [args.work_dir / name for name in ('settings.json', 'alignment_summary.json', 'common_intervals.json')]
    if (args.work_dir / 'reused_action_results.json').is_file():
        paths.append(args.work_dir / 'reused_action_results.json')
    paths += sorted((args.work_dir / 'sources/real/sources').glob('*.npz'))
    paths += [solution(args.work_dir, name, row['episode']) for name in STREAMS for row in settings['episodes']]
    for name in STREAMS:
        directory = args.work_dir / name / 'equality_margin15'
        report = json.loads((directory / 'summary.json').read_text())
        if report['completed'] != 1261 or report['failed']:
            raise ValueError(f'Final IK is incomplete: {directory}')
        paths += [directory / 'summary.json', directory / 'config.json']
    if len(list((args.work_dir / 'sources/real/sources').glob('*.npz'))) != 1261 or not all(p.is_file() for p in paths):
        raise ValueError('Alignment or final IK results are incomplete')
    directory = 'cape_timeoffset_causal_ik_results' if sampling == 'official_causal' else 'cape_timeoffset_ik_results'
    target = args.work_dir / ('abc_' + directory + '.tar.gz')
    with tarfile.open(target.with_suffix('.part'), 'w:gz') as archive:
        for path in paths:
            archive.add(path, arcname=str(Path(directory) / path.relative_to(args.work_dir)))
    target.with_suffix('.part').replace(target)
    print(f'Packed {target}; SHA256={digest(target)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('align', 'solve', 'pack', 'export', 'cameras'), required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--sampling', choices=SAMPLING_METHODS, default='cubic')
    parser.add_argument('--reuse-action-results', type=Path, help='Previously completed XML-base final action IK; verify every sequence before reuse')
    parser.add_argument('--raw-root', type=Path, default=Path('/media/ps/T7/Datasets/ABC-130k/ABC-130k'))
    parser.add_argument('--state-sources', type=Path, default=ROOT / 'outputs/all_motion_states_margin15_median_20261101/source')
    parser.add_argument('--action-sources', type=Path, default=ROOT / 'outputs/median_base_grid_fallback_bounded_ik_20261026')
    parser.add_argument('--grid', type=Path, default=Path('/media/ps/T7/Datasets/ABC-130k/eef_pose_grid_margin10_gpu_20261029'))
    parser.add_argument('--grid-index', type=Path, default=Path('/media/ps/T7/Datasets/ABC-130k/eef_pose_grid_margin10_index_20261029'))
    parser.add_argument('--calibration-path', type=Path, default=ROOT / 'outputs/cape_calibration/calibrations.json.gz')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'outputs/cape_calibration/models')
    parser.add_argument('--source-root', type=Path, help='Server original official exported dataset')
    parser.add_argument('--output', type=Path, help='Server paired dataset root; owns both/ and state_only/')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--dp-workers', type=int)
    parser.add_argument('--ceres-workers', type=int)
    parser.add_argument('--equality-workers', type=int, default=12)
    parser.add_argument('--episodes', nargs='+', help='Explicit local pilot episode IDs; never accepted for training')
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.workers < 1 or args.equality_workers < 1 or any(
            value is not None and value < 1 for value in (args.dp_workers, args.ceres_workers)):
        parser.error('Worker counts must be positive')
    if args.stage in ('export', 'cameras') and (args.source_root is None or args.output is None):
        parser.error('Server stages require --source-root and --output')
    if args.output and args.source_root and (args.output.is_relative_to(args.source_root) or args.source_root.is_relative_to(args.output)
                        or args.work_dir.is_relative_to(args.output) or args.output.is_relative_to(args.work_dir)):
        parser.error('Use separate source, IK work and output directories')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / 'pipeline.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            globals()[args.stage](args)
        except Exception:
            save_json(args.work_dir / 'runtime.json', dict(status='failed', stage=args.stage, updated=time.time()))
            raise
        save_json(args.work_dir / 'runtime.json', dict(status='complete', stage=args.stage, updated=time.time()))


if __name__ == '__main__':
    main()
