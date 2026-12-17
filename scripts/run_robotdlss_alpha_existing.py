"""Blend an existing sim-success/DLSS-failure world; reuse both endpoints."""
import argparse
import json
import re
import subprocess
import time
import traceback
from pathlib import Path

from scripts import run_robotdlss_alpha_world69 as original
from scripts.run_robotdlss_alpha_policyseed import (
    EXPECTED_RUNTIME, audit_rgb_memory, lines, phase, read, wait_file,
)

WORLD = 58
SEED = 186109139
WORLD_SEED = 20260569
PLAN = {'coordinator': (.015625, .125, .75),
        'node_a': (.03125, .25), 'node_b': (.0625, .5)}
BASELINE = Path('/mnt/afs/L202500703/abc_storage/output/'
    'eval_cape_wrists_topavg_calibrated_sim_noise40_real_sim_xml_direct_strict_100k_highres_'
    'pseed186109139_20261213_061602/summary.json')
DLSS_ROOT = Path('/data/abc_robotdlss_eval/'
    'eval_robotdlss_group0_pseed186109139_20261213_203755_gGfW6m')


def existing_endpoints(baseline, log, metadata):
    assert baseline['config']['policy_seed'] == SEED
    assert baseline['config']['seed'] == WORLD_SEED - WORLD
    world = next(w for w in baseline['worlds'] if w['world_index'] == WORLD)
    assert world['success'] and world['world_seed'] == WORLD_SEED
    pattern = rf'^world={WORLD:03d} done success=(True|False) reward=([\d.\-]+) steps=(\d+)$'
    matches = re.findall(pattern, log, re.MULTILINE)
    assert len(matches) == 1 and matches[0][0] == 'False'
    assert metadata['speed'] == 'reference' and metadata['temporal'] and metadata['memory']
    dt = baseline['resolved_physics']['physics_dt'] * baseline['resolved_physics']['control_decimation']
    return [dict(alpha=0., success=False, reward=float(matches[0][1]),
                 steps=int(matches[0][2]), simulation_seconds=int(matches[0][2])*dt,
                 historical_reference=True, source=str(DLSS_ROOT/'eval.log')),
            dict(alpha=1., success=True, reward=world['reward'], steps=world['steps'],
                 simulation_seconds=world['steps']*dt, historical_reference=True,
                 source=str(BASELINE))]


def initialize(root):
    (root/'setup_claim').mkdir()
    for name in ('cases', 'claims', 'logs', 'commands', 'workers'):
        (root/name).mkdir(exist_ok=True)
    baseline = read(BASELINE)
    endpoints = existing_endpoints(baseline, (DLSS_ROOT/'eval.log').read_text(),
                                   read(DLSS_ROOT/'robotdlss/inference.json'))
    original.save(root/'protocol.json', dict(world=WORLD, policy_seed=SEED,
        world_seed=WORLD_SEED, checkpoint=baseline['checkpoint'], baseline=str(BASELINE),
        endpoints=endpoints, plan=PLAN, alpha_definition='Original sim RGB weight, constant for the whole episode.',
        endpoint_policy='Reuse both existing evaluations; no endpoint rerun.',
        local_refinement_rounds=2))


def rows(root):
    return sorted(read(root/'protocol.json')['endpoints'] +
        [read(p) for p in (root/'cases').glob('*/case_record.json')], key=lambda r: r['alpha'])


def run_case(root, group, alpha):
    assert 0 < alpha < 1, 'Existing endpoints must never be rerun'
    name = 'alpha_' + format(alpha, '.10g').replace('.', 'p')
    (root/'claims'/name).mkdir()
    case = root/'cases'/name
    assert not case.exists()
    assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                       '--format=csv,noheader'], text=True).strip(), 'GPU occupied'
    protocol = read(root/'protocol.json')
    argv = list(read(original.ROOT/'launch.json')['argv'])
    assert '--alpha-after' not in argv and '--initial-inferences' not in argv
    for key, value in (('--baseline', str(BASELINE)), ('--world', str(WORLD)),
                       ('--alpha', str(alpha)), ('--output', str(case))):
        argv[argv.index(key)+1] = value
    if '--record-actions' not in argv:
        argv.append('--record-actions')
    original.save(root/'commands'/f'{name}.json', dict(argv=argv, group=group))
    phase(root, group, 'running', world=WORLD, policy_seed=SEED, alpha=alpha, case=name)
    with (root/'logs'/f'{name}.log').open('x') as log:
        child = subprocess.Popen(argv, cwd=original.SOURCE, env=original.env(),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        (root/'logs'/f'{name}.pid').write_text(str(child.pid))
        code = child.wait()
    (root/'logs'/f'{name}.exit_code').write_text(str(code)+'\n')
    assert code == 0, f'{name}: probe exited {code}'
    result = read(case/'result.json'); receipt = result['receipt']
    assert receipt['alpha_sim_weight'] == alpha
    assert receipt['world_index'] == WORLD and receipt['world_seed'] == WORLD_SEED
    assert receipt['policy_seed'] == SEED and receipt['checkpoint'] == protocol['checkpoint']
    assert receipt['same_historical_scene'] and receipt['shadows'] and all(receipt['shadows'])
    assert receipt['policy_runtime'] == EXPECTED_RUNTIME
    config = read(case/'effective_config.json')
    expected = read(original.ROOT/'alpha_0'/'effective_config.json')
    config.pop('output_dir'); expected.pop('output_dir'); expected['world_indices'] = [WORLD]
    assert config == expected, 'Inference config changed beyond world/output'
    proof = audit_rgb_memory(case, alpha, receipt)
    proof.update(config_matches=True, same_historical_scene=True,
                 strict_policy_runtime=receipt['policy_runtime'])
    original.save(case/'alpha_audit.json', proof)
    phase(root, group, 'packaging_video', world=WORLD, policy_seed=SEED, alpha=alpha, case=name)
    with (root/'logs'/f'{name}.package.log').open('x') as log:
        subprocess.run([original.PYTHON, str(original.SOURCE/'scripts/package_robotdlss_alpha_video.py'),
            str(case)], env=original.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(case/'run/summary.json')
    rewards = [m['reward'] for m in summary['worlds'][0]['chunk_metrics'] if 'reward' in m]
    dt = summary['resolved_physics']['physics_dt'] * summary['resolved_physics']['control_decimation']
    row = dict(alpha=alpha, world=WORLD, policy_seed=SEED, case=name, group=group,
        success=result['success'], reward=result['reward'], max_reward=result['max_reward'],
        steps=result['steps'], simulation_seconds=result['steps']*dt,
        mean_chunk_reward=sum(rewards)/len(rewards), audit=proof,
        video=read(case/'video_report.json'))
    original.save(case/'case_record.json', row)
    return row


def main(root, group):
    root.mkdir(parents=True, exist_ok=True)
    worker = root/'workers'/group; worker.mkdir(parents=True)
    phase(root, group, 'waiting_for_protocol')
    if group == 'coordinator':
        initialize(root)
    wait_file(root, root/'protocol.json')
    measured = [run_case(root, group, a) for a in PLAN[group]]
    original.save(worker/'coarse_done.json', dict(rows=measured))
    if group == 'coordinator':
        phase(root, group, 'waiting_for_coarse_workers')
        for g in PLAN:
            wait_file(root, root/'workers'/g/'coarse_done.json')
        for _ in range(2):
            measured = rows(root)
            high = min(r['alpha'] for r in measured if r['success'])
            low = max(r['alpha'] for r in measured if not r['success'] and r['alpha'] < high)
            run_case(root, group, (low+high)/2)
        measured = rows(root)
        high = min(r['alpha'] for r in measured if r['success'])
        low = max(r['alpha'] for r in measured if not r['success'] and r['alpha'] < high)
        original.save(root/'final_report.json', dict(world=WORLD, policy_seed=SEED, rows=measured,
            smallest_tested_successful_alpha=high, nearest_tested_lower_failure=low,
            caveat='Both endpoints are historical references; this is a tested bracket, not a monotonic global threshold.'))
    phase(root, group, 'complete', world=WORLD, policy_seed=SEED)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--group', choices=PLAN, required=True)
    args = parser.parse_args()
    try:
        main(args.root, args.group)
    except BaseException:
        (args.root/'workers'/args.group).mkdir(parents=True, exist_ok=True)
        original.save(args.root/'workers'/args.group/'error.json', dict(error=traceback.format_exc()))
        phase(args.root, args.group, 'error', error=traceback.format_exc())
        raise
