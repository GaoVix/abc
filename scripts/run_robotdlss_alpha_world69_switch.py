"""Switch 1.5625% -> 3.125% after N real policy inferences on world 69."""
from pathlib import Path
import json
import shutil
import subprocess
import traceback

import numpy as np
from PIL import Image

from scripts import run_robotdlss_alpha_world69 as experiment
from scripts.compare_robotdlss_alpha_repeats import compare
from scripts.probe_robotdlss_alpha import mix_rgb

BASE = experiment.ROOT
ROOT = BASE / 'switch_by_inference_20261217'
PRIOR = BASE / 'repeat_0p015625_0p03125_20261217' / 'alpha_0p015625'
LOW, HIGH = .015625, .03125
COARSE = (8, 16, 32, 48, 64, 72, 74)


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def next_midpoint(low, high):
    return (low + high) // 2 if high - low > 1 else None


def audit(case, n):
    """Check actual schedule pixels, real infer calls, memory and baseline prefix."""
    result = read(case / 'result.json')
    receipt = result['receipt']
    config, old_config = [read(p / 'effective_config.json') for p in (case, PRIOR)]
    config.pop('output_dir'); old_config.pop('output_dir')
    assert config == old_config, 'Inference config changed'
    old_receipt = read(PRIOR / 'receipt.json')
    for key in ('checkpoint', 'world_seed', 'policy_seed', 'physics', 'initial_hashes'):
        assert receipt[key] == old_receipt[key], key
    runtime = receipt['policy_runtime']
    assert runtime == old_receipt['policy_runtime'], 'Policy determinism flags changed'
    obs = records(case / 'observations.jsonl')
    old_obs = records(PRIOR / 'observations.jsonl')
    calls = records(case / 'inference_calls.jsonl')
    assert len(calls) == len(obs) == receipt['observations'] == receipt['real_inference_calls']
    assert receipt['alpha_schedule']['initial_inferences'] == n
    checked_pixels = 0
    for i, (ob, call) in enumerate(zip(obs, calls)):
        alpha = LOW if i < n else HIGH
        assert ob['inference_number'] == call['inference_number'] == i + 1
        assert call['frame'] == ob['frame'] == i
        assert ob['time_s'] == call['time_s']
        assert ob['alpha_sim_weight'] == call['alpha_sim_weight'] == alpha
        folder = case / 'policy_observations' / f'{i:04d}'
        for cam in ('top', 'left', 'right'):
            sim, converted, actual = [np.array(Image.open(folder / f'{cam}_{kind}.png'))
                                     for kind in ('sim', 'converted', 'policy')]
            assert np.array_equal(mix_rgb(sim, converted, alpha), actual), (i, cam, 'blend')
            checked_pixels += 1
            if i < n:
                assert ob['time_s'] == old_obs[i]['time_s']
                assert ob['hashes'][cam] == old_obs[i]['hashes'][cam], (i, cam, 'prefix')
            elif i == n and i < len(old_obs):
                for kind in ('sim', 'converted'):
                    assert ob['hashes'][cam][kind] == old_obs[i]['hashes'][cam][kind], (i, cam, kind)
    # RTC captures the next observation before the current chunk's last actions.
    # Those old actions still execute; changed controls start at chunk N.
    new_trace, old_trace = [np.load(p / 'trajectory.npz') for p in (case, PRIOR)]
    execute = config['execute_chunk_dim']
    prefix_rows = min(n * execute + 1, len(new_trace['state']), len(old_trace['state']))
    assert np.array_equal(new_trace['state'][:prefix_rows], old_trace['state'][:prefix_rows]), 'Physics/control prefix changed'
    assert np.array_equal(new_trace['time'][:prefix_rows], old_trace['time'][:prefix_rows])
    memory_path = Path('run/robotdlss/episode_000_seed20260580/memory.jsonl')
    memory, old_memory = [records(p / memory_path) for p in (case, PRIOR)]
    assert len(memory) == len(obs) and memory[0]['previous_time_s'] is None
    assert all(m['temporal'] and m['memory'] and m['anchor_time_s'] == 0 for m in memory)
    assert all(b['previous_time_s'] == a['time_s'] for a, b in zip(memory, memory[1:]))
    assert all(all(m['generator_context'][cam]['memory_supplied'] for cam in ('top','left','right')) for m in memory[1:])
    assert memory[:min(n+1, len(memory))] == old_memory[:min(n+1, len(memory))], 'Pre-switch memory changed'
    if len(obs) > n:
        assert receipt['alpha_schedule']['switch_observation'] == dict(
            frame=n, inference_number=n+1, time_s=obs[n]['time_s'])
    report = dict(initial_inferences=n, first_after_inference=n+1, config_matches=True,
        strict_policy_runtime=runtime, rgb_mix_frames_checked=checked_pixels,
        baseline_prefix_observations=min(n, len(obs)), baseline_exact_physics_control_rows=prefix_rows,
        memory_continuous=True, real_inferences=len(calls),
        switched=receipt['alpha_schedule']['switch_observation'] is not None,
        switch_observation=receipt['alpha_schedule']['switch_observation'])
    experiment.save(case / 'schedule_audit.json', report)
    return report


def run_case(n, label=None):
    label = label or f'switch_N{n:03d}'
    manifest = read(ROOT / 'launch.json')
    argv = manifest['argv']
    argv[argv.index('--initial-inferences')+1] = str(n)
    experiment.save(ROOT / 'launch.json', manifest)
    row = experiment.case(LOW, label)
    return finalize_scheduled_case(row, n)


def finalize_scheduled_case(row, n):
    """Audit and publish one completed scheduled case; never rerun its probe."""
    label = row['case']
    assert row['video_exit_code'] == 0
    row.update(initial_inferences=n, alpha_after=HIGH)
    proof = audit(ROOT / label, n)
    row.update(switched=proof['switched'], switch_observation=proof['switch_observation'])
    summary = read(ROOT / label / 'run/summary.json')
    dt = summary['resolved_physics']['physics_dt'] * summary['resolved_physics']['control_decimation']
    row['simulation_seconds'] = row['steps'] * dt
    assert not row['success'] or row['switched'], 'Succeeded before the requested switch'
    for filename in ('before_after.mp4', 'poster.jpg'):
        shutil.copyfile(ROOT / label / filename, BASE / f'{label}_{filename}')
    experiment.save(ROOT / 'results.json', experiment.ROWS)
    return row


def main():
    ROOT.mkdir(exist_ok=False)
    assert read(PRIOR / 'result.json')['success']
    assert not read(PRIOR.parent / 'alpha_0p03125' / 'result.json')['success']
    experiment.ROOT = ROOT
    experiment.ROWS.clear()
    manifest = read(BASE / 'launch.json')
    manifest['argv'] += ['--record-actions', '--alpha-after', str(HIGH), '--initial-inferences', '8']
    experiment.save(ROOT / 'launch.json', manifest)
    experiment.save(ROOT / 'protocol.json', dict(world=69, initial_alpha=LOW, alpha_after=HIGH,
        convention='First N real inference observations at LOW; observation/inference N+1 at HIGH; warmup excluded.',
        coarse_n=COARSE, references=str(PRIOR),
        refinement='Local bisection of last-failure/first-success interval, followed by exact repeat of both adjacent N values.',
        caveat='A local tested boundary; skipped N values outside it may be nonmonotonic. No universal monotonic threshold claim.'))
    low, high = 0, None  # N=0 is the already twice-verified constant-HIGH failure.
    for n in COARSE:
        row = run_case(n)
        if row['success']:
            high = n
            break
        low = n
    if high is None:
        experiment.save(ROOT / 'final_report.json', dict(rows=experiment.ROWS,
            no_successful_switch_observed=True, note='Constant LOW remains a previously verified successful control.'))
        experiment.phase('complete_no_successful_switch')
        return
    while (middle := next_midpoint(low, high)) is not None:
        if run_case(middle)['success']:
            high = middle
        else:
            low = middle
    repeats = []
    for n in (low, high):
        if n == 0:
            continue  # Already replayed constant HIGH twice; no new N=0 case here.
        row = run_case(n, f'switch_N{n:03d}_repeat')
        prior = ROOT / f'switch_N{n:03d}'
        proof = compare(prior, ROOT / row['case'])
        assert proof['full_recorded_reproduction'], 'Scheduled inference did not reproduce'
        assert read(prior / 'receipt.json')['alpha_schedule'] == read(ROOT / row['case'] / 'receipt.json')['alpha_schedule']
        repeats.append(proof)
        experiment.save(ROOT / 'repeat_comparisons.json', repeats)
    experiment.save(ROOT / 'final_report.json', dict(rows=experiment.ROWS, repeat_comparisons=repeats,
        local_last_failed_n=low, local_first_successful_n=high,
        smallest_tested_successful_n=min(r['initial_inferences'] for r in experiment.ROWS if r['success']),
        caveat='Single fixed world/seeds. Local adjacent tested boundary; untested N values can be nonmonotonic.'))
    experiment.phase('complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if experiment.ROOT == ROOT and ROOT.exists():
            experiment.phase('error', error=traceback.format_exc())
        raise
