"""Find a different policy seed's sim-success/DLSS-failure pair, then blend RGB."""
import argparse
import hashlib
import json
import socket
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import run_robotdlss_alpha_world69 as original
from scripts.probe_robotdlss_alpha import mix_rgb


WORLD = 69
PLAN = {'coordinator': (.015625,), 'node_a': (.03125, .25),
        'node_b': (.0625, .5), 'node_c': (.125, .75)}
CAMS = ('top', 'left', 'right')
EXPECTED_RUNTIME = dict(strict=True, cudnn_deterministic=True, cudnn_benchmark=False,
    cudnn_tf32=False, matmul_tf32=False, flash_sdp=False,
    mem_efficient_sdp=False, math_sdp=True)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def label(seed, alpha):
    return f'pseed{seed}_alpha_' + format(alpha, '.10g').replace('.', 'p')


def phase(root, group, name, **extra):
    original.save(root/'workers'/group/'status.json', dict(
        phase=name, host=socket.gethostname(), updated_unix=time.time(), **extra))


def select_candidates(records):
    eligible = [r for r in records if r['policy_seed'] != 186109139
                and r['world69_success'] and r['checkpoint_match']
                and not r['config_diff'] and r['worlds'] == 100]
    eligible.sort(key=lambda r: (r['world69_steps'], r['policy_seed']))
    assert len({r['policy_seed'] for r in eligible}) == len(eligible)
    return eligible


def audit_rgb_memory(case, alpha, receipt):
    """Check every actual RGB mixture and each official memory transition."""
    assert 'alpha_schedule' not in receipt, 'Expected a constant alpha'
    obs = lines(case/'observations.jsonl')
    assert obs and len(obs) == receipt['observations']
    checked = 0
    for i, row in enumerate(obs):
        assert row['frame'] == i
        for cam in CAMS:
            folder = case/'policy_observations'/f'{i:04d}'
            arrays = {kind: np.array(Image.open(folder/f'{cam}_{kind}.png'))
                      for kind in ('sim', 'converted', 'policy')}
            assert np.array_equal(mix_rgb(arrays['sim'], arrays['converted'], alpha),
                                  arrays['policy']), (i, cam, 'actual blend')
            for kind, array in arrays.items():
                assert hashlib.sha256(array.transpose(2, 0, 1).tobytes()).hexdigest() == row['hashes'][cam][kind]
            checked += 1
    memory = lines(case/'run'/'robotdlss'/
                   f"episode_000_seed{receipt['world_seed']}"/'memory.jsonl')
    assert len(memory) == len(obs) and memory[0]['previous_time_s'] is None
    for i, record in enumerate(memory):
        assert record['temporal'] and record['memory'] and record['anchor_time_s'] == 0
        assert record['time_s'] == obs[i]['time_s']
        if i:
            assert record['previous_time_s'] == memory[i-1]['time_s']
            assert all(record['generator_context'][cam]['memory_supplied'] for cam in CAMS)
    return dict(rgb_mix_frames_checked=checked, fixed_alpha_checked=True, memory_continuous=True)


def initialize(root):
    (root/'setup_claim').mkdir(exist_ok=False)
    for name in ('cases', 'claims', 'logs', 'commands', 'workers', 'waves'):
        (root/name).mkdir(exist_ok=True)
    candidates = select_candidates(read(root/'baseline_inventory.json'))
    assert candidates
    manifest = read(original.ROOT/'launch.json')
    argv = manifest['argv']
    assert '--initial-inferences' not in argv and '--alpha-after' not in argv
    assert int(argv[argv.index('--world')+1]) == WORLD
    if '--record-actions' not in argv:
        argv.append('--record-actions')
    reference = read(argv[argv.index('--baseline')+1])
    cfg = reference['config']
    for candidate in candidates:
        baseline = read(candidate['baseline'])
        assert baseline['checkpoint'] == reference['checkpoint']
        assert {k: v for k, v in baseline['config'].items() if k not in ('policy_seed', 'output_dir')} == {
            k: v for k, v in cfg.items() if k not in ('policy_seed', 'output_dir')}
        world = next(w for w in baseline['worlds'] if w['world_index'] == WORLD)
        assert world['success'] and world['world_seed'] == cfg['seed'] + WORLD == 20260580
        candidate['raw_reference'] = dict(alpha=1., policy_seed=candidate['policy_seed'],
            world=WORLD, success=True, reward=world['reward'], max_reward=world['max_reward'],
            steps=world['steps'], simulation_seconds=world['steps']*.034,
            historical_reference=True, baseline=candidate['baseline'])
    original.save(root/'launch.json', manifest)
    original.save(root/'protocol.json', dict(world=WORLD, world_seed=20260580,
        checkpoint=reference['checkpoint'], candidates=candidates, plan=PLAN,
        alpha_definition='Original sim RGB weight, constant throughout each episode.',
        screening='Test other policy seeds on world 69; reuse their completed raw-sim evaluations.',
        selection='Among failed RobotDLSS cases in the first failing wave, minimize peak then mean reward.',
        local_refinement_rounds=2,
        unchanged='Historical checkpoint/policy settings/physics/shadows; continuous official RobotDLSS memory.',
        caveat='Report the smallest tested successful weight; no global monotonicity assumption.'))


def wait_file(root, path, timeout=43200):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            try:
                return read(path)
            except json.JSONDecodeError:
                pass  # A shared-filesystem client may briefly see an incomplete cached read.
        errors = list((root/'workers').glob('*/error.json'))
        if errors:
            raise RuntimeError('Worker failed: ' + str(errors[0]))
        time.sleep(3)
    raise TimeoutError(str(path))


def run_case(root, group, seed, alpha):
    name = label(seed, alpha)
    (root/'claims'/name).mkdir(exist_ok=False)
    case = root/'cases'/name
    assert not case.exists()
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                        '--format=csv,noheader'], text=True).strip(), 'GPU occupied'
    protocol = read(root/'protocol.json')
    candidate = next(c for c in protocol['candidates'] if c['policy_seed'] == seed)
    argv = list(read(root/'launch.json')['argv'])
    argv[argv.index('--baseline')+1] = candidate['baseline']
    argv[argv.index('--alpha')+1] = str(alpha)
    argv[argv.index('--output')+1] = str(case)
    original.save(root/'commands'/f'{name}.json', dict(argv=argv, group=group))
    phase(root, group, 'running', case=name, policy_seed=seed, alpha=alpha)
    with (root/'logs'/f'{name}.log').open('x') as log:
        child = subprocess.Popen(argv, cwd=original.SOURCE, env=original.env(),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        (root/'logs'/f'{name}.pid').write_text(str(child.pid))
        code = child.wait()
    (root/'logs'/f'{name}.exit_code').write_text(str(code)+'\n')
    if code:
        raise RuntimeError(f'{name}: probe exited {code}')
    result = read(case/'result.json'); receipt = result['receipt']
    assert receipt['alpha_sim_weight'] == alpha
    assert receipt['world_index'] == WORLD and receipt['world_seed'] == 20260580
    assert receipt['policy_seed'] == seed and receipt['checkpoint'] == protocol['checkpoint']
    assert receipt['same_historical_scene'] and receipt['shadows'] and all(receipt['shadows'])
    assert receipt['policy_runtime'] == EXPECTED_RUNTIME
    config = read(case/'effective_config.json')
    expected = read(original.ROOT/'alpha_0'/'effective_config.json')
    config.pop('output_dir'); expected.pop('output_dir'); expected['policy_seed'] = seed
    assert config == expected, 'Config changed beyond policy seed/output'
    pure = read(original.ROOT/'alpha_1_ready'/'result.json')['receipt']
    assert receipt['initial_hashes'] == pure['initial_hashes']
    assert receipt['physics'] == pure['physics']
    proof = audit_rgb_memory(case, alpha, receipt)
    initial = lines(case/'observations.jsonl')[0]
    reference = lines(original.ROOT/'alpha_0'/'observations.jsonl')[0]
    assert all(initial['hashes'][cam][kind] == reference['hashes'][cam][kind]
               for cam in CAMS for kind in ('sim', 'converted')), 'Initial image/scene changed'
    proof.update(config_matches=True, same_initial_state=True, strict_policy_runtime=receipt['policy_runtime'])
    original.save(case/'alpha_audit.json', proof)
    phase(root, group, 'packaging_video', case=name, policy_seed=seed, alpha=alpha)
    with (root/'logs'/f'{name}.package.log').open('x') as log:
        subprocess.run([original.PYTHON, str(original.SOURCE/'scripts/package_robotdlss_alpha_video.py'),
                        str(case)], env=original.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(case/'run'/'summary.json')
    dt = summary['resolved_physics']['physics_dt'] * summary['resolved_physics']['control_decimation']
    rewards = [c['reward'] for c in summary['worlds'][0]['chunk_metrics'] if 'reward' in c]
    row = dict(alpha=alpha, case=name, group=group, policy_seed=seed, world=WORLD,
        success=result['success'], reward=result['reward'], max_reward=result['max_reward'],
        steps=result['steps'], simulation_seconds=result['steps']*dt,
        mean_chunk_reward=sum(rewards)/len(rewards), audit=proof,
        video=read(case/'video_report.json'))
    original.save(case/'case_record.json', row)
    return row


def measured_rows(root, seed):
    rows = [read(p) for p in (root/'cases').glob('*/case_record.json')]
    rows = [r for r in rows if r['policy_seed'] == seed]
    candidate = next(c for c in read(root/'protocol.json')['candidates'] if c['policy_seed'] == seed)
    return sorted(rows + [candidate['raw_reference']], key=lambda r: r['alpha'])


def screen(root, group):
    protocol = wait_file(root, root/'protocol.json')
    candidates = protocol['candidates']; rank = list(PLAN).index(group)
    for wave in range((len(candidates)+len(PLAN)-1)//len(PLAN)):
        folder = root/'waves'/f'{wave:02d}'; folder.mkdir(exist_ok=True)
        index = wave*len(PLAN)+rank
        row = run_case(root, group, candidates[index]['policy_seed'], 0.) if index < len(candidates) else None
        original.save(folder/f'{group}.json', dict(row=row))
        phase(root, group, 'waiting_for_seed_screening', wave=wave)
        if group == 'coordinator':
            wave_rows = [wait_file(root, folder/f'{g}.json')['row'] for g in PLAN]
            failed = [r for r in wave_rows if r is not None and not r['success']]
            if failed:
                selected = min(failed, key=lambda r: (r['max_reward'], r['mean_chunk_reward'],
                    next(c['world69_steps'] for c in candidates if c['policy_seed'] == r['policy_seed'])))
                decision = dict(action='selected', policy_seed=selected['policy_seed'], pilot=selected)
                original.save(root/'selection.json', decision)
            else:
                decision = dict(action='next' if (wave+1)*len(PLAN) < len(candidates) else 'no_candidate')
            original.save(folder/'decision.json', decision)
        decision = wait_file(root, folder/'decision.json')
        if decision['action'] != 'next':
            return decision
    raise AssertionError('Screening did not produce a final decision')


def main(root, group):
    root.mkdir(parents=True, exist_ok=True)
    worker = root/'workers'/group; worker.mkdir(parents=True, exist_ok=False)
    phase(root, group, 'waiting_for_protocol')
    if group == 'coordinator':
        initialize(root)
    decision = screen(root, group)
    if decision['action'] == 'no_candidate':
        phase(root, group, 'complete_no_candidate')
        return
    seed = decision['policy_seed']
    rows = [run_case(root, group, seed, alpha) for alpha in PLAN[group]]
    original.save(worker/'coarse_done.json', dict(rows=rows))
    if group == 'coordinator':
        phase(root, group, 'waiting_for_coarse_workers', policy_seed=seed)
        for name in PLAN:
            wait_file(root, root/'workers'/name/'coarse_done.json')
        for _ in range(2):
            measured = measured_rows(root, seed)
            high = min(r['alpha'] for r in measured if r['success'])
            low = max(r['alpha'] for r in measured if not r['success'] and r['alpha'] < high)
            run_case(root, group, seed, (low+high)/2)
        measured = measured_rows(root, seed)
        high = min(r['alpha'] for r in measured if r['success'])
        low = max(r['alpha'] for r in measured if not r['success'] and r['alpha'] < high)
        original.save(root/'final_report.json', dict(rows=measured, world=WORLD,
            policy_seed=seed, smallest_tested_successful_alpha=high,
            nearest_tested_lower_failure=low,
            caveat='Raw sim is an existing evaluation reference. The measured bracket is not a global monotonic threshold.'))
    phase(root, group, 'complete', policy_seed=seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--group', choices=PLAN, required=True)
    args = parser.parse_args()
    try:
        main(args.root, args.group)
    except BaseException:
        worker = args.root/'workers'/args.group
        if worker.exists():
            original.save(worker/'error.json', dict(error=traceback.format_exc()))
            phase(args.root, args.group, 'error', error=traceback.format_exc())
        raise
