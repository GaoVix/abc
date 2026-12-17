"""Detached serial orchestration for the already published single-world probe."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/data/abc_alpha_world69_20261216')
SOURCE = ROOT / 'source'
PYTHON = '/mnt/afs/L202500703/abc/.venv/bin/python'
ROWS = []


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def phase(label, **extra):
    save(ROOT / 'experiment_status.json', dict(phase=label, updated_unix=time.time(),
                                             completed=ROWS, **extra))


def env():
    value = os.environ.copy()
    for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        value.pop(name, None)
    value.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='0', PYTHONUNBUFFERED='1',
        PYTHONFAULTHANDLER='1', MUJOCO_GL='egl', TMPDIR='/tmp', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_XET='1', PYTHONPATH=str(SOURCE))
    return value


def case(alpha, label):
    output = ROOT / label
    phase('running', alpha=alpha, case=label)
    assert subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                   '--format=csv,noheader'], text=True).strip() == '', 'GPU occupied'
    manifest = json.loads((ROOT / 'launch.json').read_text())
    argv = manifest['argv']
    argv[argv.index('--alpha') + 1] = str(alpha)
    argv[argv.index('--output') + 1] = str(output)
    assert not output.exists(), f'Refusing duplicate case {output}'
    with (ROOT / f'{label}.log').open('w') as log:
        process = subprocess.Popen(argv, cwd=SOURCE, env=env(), stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT)
        (ROOT / f'{label}.pid').write_text(str(process.pid))
        code = process.wait()
    return finish_case(alpha, label, code)


def finish_case(alpha, label, code):
    """Package an already finished probe without launching another inference."""
    output = ROOT / label
    (ROOT / f'{label}.exit_code').write_text(str(code))
    if code:
        raise RuntimeError(f'{label} failed with exit {code}; see {label}.log')
    result = json.loads((output / 'result.json').read_text())
    receipt = result['receipt']
    assert receipt['same_historical_scene'] and receipt['shadows'] and all(receipt['shadows'])
    summary = json.loads((output / 'run/summary.json').read_text())
    config = summary['config']
    assert config['deterministic_inference'] and not config['fast_inference']
    assert config['policy_seed'] == 186109139 and config['world_indices'] == [69]
    assert config['rtc'] and config['rtc_prefix_length'] == 4 and config['rtc_inference_lead_steps'] == 4
    if ROWS:
        reference = json.loads((ROOT / ROWS[0]['case'] / 'result.json').read_text())['receipt']
        assert receipt['initial_hashes'] == reference['initial_hashes'], 'Initial states changed'
        assert receipt['physics'] == reference['physics'], 'Physics changed'
    if alpha < 1:
        memory_path = output / 'run/robotdlss/episode_000_seed20260580/memory.jsonl'
        records = [json.loads(line) for line in memory_path.read_text().splitlines()]
        assert len(records) == receipt['observations']
        assert records[0]['previous_time_s'] is None
        for record in records[1:]:
            assert record['previous_time_s'] is not None
            assert all(record['generator_context'][cam]['memory_supplied'] for cam in ('top', 'left', 'right'))
    metrics = summary['worlds'][0]['chunk_metrics']
    rewards = [m['reward'] for m in metrics if 'reward' in m]
    row = dict(alpha=alpha, case=label, success=result['success'], reward=result['reward'],
        max_reward=result['max_reward'], steps=result['steps'], grasp=result['grasp'],
        mean_chunk_reward=sum(rewards) / len(rewards) if rewards else None)
    ROWS.append(row)
    phase('packaging_video', alpha=alpha, case=label)
    with (ROOT / f'{label}.package.log').open('w') as log:
        packaged = subprocess.run([PYTHON, str(SOURCE / 'scripts/package_robotdlss_alpha_video.py'), str(output)],
                                 env=env(), stdout=log, stderr=subprocess.STDOUT)
    row['video_exit_code'] = packaged.returncode
    if packaged.returncode == 0:
        shutil.copyfile(output / 'before_after.mp4', ROOT / f'{label}_before_after.mp4')
        shutil.copyfile(output / 'poster.jpg', ROOT / f'{label}_poster.jpg')
    save(ROOT / 'results.json', ROWS)
    return row


def main():
    assert 'CPU_SCENE_RESET_MATCHES_HISTORICAL_WORLD69' in (ROOT / 'asset_preflight.log').read_text()
    save(ROOT / 'experiment_source.json', dict(git_commit=subprocess.check_output(
        ['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip(),
        ordering='alpha 1 first; alpha 0 second; only sweep after expected endpoints reproduce'))
    sim = case(1, 'alpha_1_ready')
    if not sim['success']:
        phase('halted_sim_endpoint_not_reproduced')
        return
    converted = case(0, 'alpha_0')
    if converted['success']:
        phase('halted_robotdlss_endpoint_not_reproduced')
        return
    save(ROOT / 'endpoints_verified.json', dict(sim=sim, robotdlss=converted,
        ready_for_blending=True, expected_pattern_reproduced=True))
    for alpha in (.25, .5, .75):
        case(alpha, 'alpha_' + str(alpha).replace('.', 'p'))
    ordered = sorted(ROWS, key=lambda row: row['alpha'])
    switches = sum(a['success'] != b['success'] for a, b in zip(ordered, ordered[1:]))
    if switches == 1:
        first_success = next(row for row in ordered if row['success'])
        high = first_success['alpha']
        low = max(row['alpha'] for row in ordered if not row['success'] and row['alpha'] < high)
        for _ in range(2):
            alpha = (low + high) / 2
            row = case(alpha, 'alpha_' + f'{alpha:.5f}'.rstrip('0').replace('.', 'p'))
            if row['success']:
                high = alpha
            else:
                low = alpha
        bracket = [low, high]
    else:
        bracket = None
    save(ROOT / 'final_report.json', dict(world_index=69, policy_seed=186109139,
        alpha_definition='original sim RGB weight', rows=sorted(ROWS, key=lambda row: row['alpha']),
        smallest_tested_success_alpha=min(row['alpha'] for row in ROWS if row['success']),
        local_failure_success_bracket=bracket, monotonic_coarse_results=switches == 1,
        caveat='A single closed-loop rollout at each weight; tested weights do not establish a global monotonic threshold.'))
    phase('complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        phase('error', error=traceback.format_exc())
        raise
