"""Wait for the existing full eval, pair its results, then blend one regression.

Only this control package is new. All GPU inference calls the previously
published probe in its original checkout; the running 100-world job is untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from robotdlss_eval_followup.comparison import compare, write_tables
from robotdlss_eval_followup.plots import alpha_plot, comparison_plot
from scripts import run_robotdlss_alpha_world69 as original
from scripts.run_robotdlss_alpha_policyseed import EXPECTED_RUNTIME, audit_rgb_memory, lines, phase, read

PLAN = {'coordinator': (.015625, .125, .75),
        'node_a': (.0025, .03125, .25), 'node_b': (.0075, .0625, .5)}
QUANTIZATION_FLOOR = .5/255


def wait(root, predicate, label, timeout=172800):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        errors = list((root/'workers').glob('*/error.json'))
        if errors:
            raise RuntimeError(f'Worker failed: {errors[0]}')
        try:
            value = predicate()
            if value is not None:
                return value
        except (FileNotFoundError, json.JSONDecodeError):
            pass  # Only retry transient reads; never restart inference.
        time.sleep(20)
    raise TimeoutError(label)


def wait_json(root, path):
    return wait(root, lambda: read(path) if path.exists() else None, str(path))


def preflight(full):
    audit = read(full/'eval/config_audit.json')
    raw = read(audit['baseline'])
    assert audit['matches_historical_config'] and audit['full_100_worlds']
    assert raw['checkpoint'] == audit['checkpoint'] and raw['config']['policy_seed'] == audit['policy_seed']
    assert raw['config']['deterministic_inference'] and not raw['config']['fast_inference']
    manifest = read(original.ROOT/'launch.json')
    old = read(manifest['argv'][manifest['argv'].index('--baseline')+1])
    skip = {'policy_seed', 'output_dir'}
    assert {k:v for k,v in raw['config'].items() if k not in skip} == {
        k:v for k,v in old['config'].items() if k not in skip}
    assert raw['checkpoint'] == old['checkpoint']
    for name in ('matplotlib', 'numpy', 'PIL'):
        __import__(name)
    return raw, audit


def completed_eval(full):
    p = full/'full100.exit_code'
    if not p.exists():
        return None
    exit_code = p.read_text().strip()
    if not exit_code:
        return None  # The shared client can see the new file before its one-byte content.
    assert exit_code == '0', 'The existing full100 job failed; see its original log'
    result = read(full/'eval/final_audit.json')
    assert result['worlds'] == result['scenes_checked'] == 100
    assert all(result[k] for k in ('config_matches', 'memory_reset_each_world', 'memory_continuous'))
    assert result['policy_runtime'] == EXPECTED_RUNTIME
    summary = read(full/'eval/run/summary.json')
    assert len(summary['worlds']) == 100
    assert {w['world_index'] for w in summary['worlds']} == set(range(100))
    return summary


def initialize(root, full):
    (root/'setup_claim').mkdir()
    raw, audit = preflight(full)

    phase(root, 'coordinator', 'waiting_for_existing_full100')
    dlss = wait(root, lambda: completed_eval(full), 'existing full100 completion')
    report = compare(raw, dlss)
    original.save(root/'comparison.json', report)
    write_tables(root, report)
    comparison_plot(root, report)
    selected = report['selection']
    if selected is None:
        original.save(root/'protocol.json', dict(no_regression=True))
        return
    world = selected['world']
    endpoints = [dict(alpha=a, success=selected[d]['success'],
        reward=selected[d]['final_reward'], max_reward=selected[d]['max_reward'],
        steps=selected[d]['steps'], simulation_seconds=selected[d]['completion_or_timeout_seconds'],
        historical_reference=True, source=str(Path(audit['baseline']) if d == 'raw' else full/'eval/run/summary.json'))
        for a, d in ((0., 'robotdlss'), (1., 'raw'))]
    meta = read(full/'eval/run/robotdlss/inference.json')
    assert meta['speed'] == 'reference' and meta['temporal'] and meta['memory']
    original.save(root/'protocol.json', dict(world=world, world_seed=selected['world_seed'],
        policy_seed=report['policy_seed'], checkpoint=report['checkpoint'], baseline=audit['baseline'],
        full_root=str(full), endpoints=endpoints, plan=PLAN, timeout_seconds=report['timeout_seconds'],
        alpha_definition='Original simulation RGB weight, fixed for the whole episode.',
        local_refinement_rounds=2, quantization_floor=QUANTIZATION_FLOOR,
        refinement_rule='Avoid weights below 0.5/255 that guarantee unchanged uint8 RGB. This analytical floor is not a measured failure point.',
        endpoints_policy='Reuse the completed raw-sim and official RobotDLSS evaluations; do not rerun either endpoint.'))


def rows(root):
    return sorted(read(root/'protocol.json')['endpoints'] +
        [read(p) for p in (root/'cases').glob('*/case_record.json')], key=lambda r:r['alpha'])


def next_alpha(measured):
    high = min(r['alpha'] for r in measured if r['success'])
    low = max(r['alpha'] for r in measured if not r['success'] and r['alpha'] < high)
    assert high > QUANTIZATION_FLOOR
    candidate = (max(low, QUANTIZATION_FLOOR)+high)/2
    assert candidate not in {r['alpha'] for r in measured}
    return candidate


def run_case(root, group, alpha):
    p = read(root/'protocol.json'); world = p['world']; seed = p['policy_seed']
    assert QUANTIZATION_FLOOR < alpha < 1
    name = 'alpha_'+format(alpha, '.10g').replace('.', 'p')
    (root/'claims'/name).mkdir()
    case = root/'cases'/name
    assert not case.exists(), 'Never overwrite or repeat a completed case'
    phase(root, group, 'waiting_for_idle_gpu', alpha=alpha, world=world)
    wait(root, lambda: True if not subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip() else None,
        'idle GPU', timeout=14400)
    argv = list(read(original.ROOT/'launch.json')['argv'])
    assert '--alpha-after' not in argv and '--initial-inferences' not in argv
    for k,v in (('--baseline',p['baseline']), ('--world',world), ('--alpha',alpha), ('--output',case)):
        argv[argv.index(k)+1] = str(v)
    if '--record-actions' not in argv:
        argv.append('--record-actions')
    original.save(root/'commands'/(name+'.json'),dict(argv=argv,group=group))
    phase(root,group,'running',case=name,world=world,policy_seed=seed,alpha=alpha)
    with (root/'logs'/(name+'.log')).open('x') as log:
        child = subprocess.Popen(argv,cwd=original.SOURCE,env=original.env(),stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT)
        (root/'logs'/(name+'.pid')).write_text(str(child.pid)+'\n')
        code = child.wait()
    (root/'logs'/(name+'.exit_code')).write_text(str(code)+'\n')
    assert code == 0, f'{name}: native probe failed, not an evaluation failure'
    result = read(case/'result.json'); receipt = result['receipt']
    assert receipt['alpha_sim_weight'] == alpha and 'alpha_schedule' not in receipt
    assert receipt['world_index'] == world and receipt['world_seed'] == p['world_seed']
    assert receipt['policy_seed'] == seed and receipt['checkpoint'] == p['checkpoint']
    assert receipt['same_historical_scene'] and receipt['shadows'] and all(receipt['shadows'])
    assert receipt['policy_runtime'] == EXPECTED_RUNTIME
    actual = read(case/'effective_config.json'); expected = read(original.ROOT/'alpha_0/effective_config.json')
    for cfg in (actual, expected): cfg.pop('output_dir')
    expected.update(policy_seed=seed,world_indices=[world])
    assert actual == expected, 'Inference settings changed beyond the requested world and policy seed'
    proof = audit_rgb_memory(case,alpha,receipt)
    first = lines(case/f"run/robotdlss/episode_000_seed{p['world_seed']}/memory.jsonl")[0]
    prior = lines(Path(p['full_root'])/f"eval/run/robotdlss/episode_{world:03d}_seed{p['world_seed']}/memory.jsonl")[0]
    assert all(first[k] == prior[k] for k in ('image_geometry','policy_resize_wh','intrinsics'))
    new_meta = read(case/'run/robotdlss/inference.json')
    old_meta = read(Path(p['full_root'])/'eval/run/robotdlss/inference.json')
    keys = ('speed','temporal','memory','process_isolated','entrypoint','short_side','seed',
            'max_refs','model_revision','flux_revision','version','core_sha256','references')
    assert all(new_meta[k] == old_meta[k] for k in keys)
    proof.update(config_matches=True,same_historical_scene=True,official_config_and_geometry_match=True,
                 strict_policy_runtime=receipt['policy_runtime'])
    original.save(case/'alpha_audit.json',proof)
    phase(root,group,'packaging_video',case=name,alpha=alpha,world=world,policy_seed=seed)
    with (root/'logs'/(name+'.package.log')).open('x') as log:
        subprocess.run([original.PYTHON,str(original.SOURCE/'scripts/package_robotdlss_alpha_video.py'),str(case)],
                       env=original.env(),stdout=log,stderr=subprocess.STDOUT,check=True)
    summary = read(case/'run/summary.json')
    dt = summary['resolved_physics']['physics_dt']*summary['resolved_physics']['control_decimation']
    rewards = [r['reward'] for r in summary['worlds'][0]['chunk_metrics']]
    row = dict(alpha=alpha,world=world,policy_seed=seed,case=name,group=group,
        success=result['success'],reward=result['reward'],max_reward=result['max_reward'],steps=result['steps'],
        simulation_seconds=result['steps']*dt,mean_logged_chunk_reward=sum(rewards)/len(rewards) if rewards else None,
        audit=proof,video=read(case/'video_report.json'))
    original.save(case/'case_record.json',row)
    alpha_plot(root,p,rows(root),'alpha_curve_after_'+name)
    return row


def finish(root):
    p = read(root/'protocol.json'); measured = rows(root)
    cases = [r for r in measured if not r.get('historical_reference')]
    assert len(cases) == 11
    initial = None
    for r in cases:
        case = root/'cases'/r['case']; receipt=read(case/'result.json')['receipt']
        first=lines(case/'observations.jsonl')[0]
        signature=(receipt['initial_hashes'],receipt['physics'],
                   {c:{k:first['hashes'][c][k] for k in ('sim','converted')} for c in ('top','left','right')})
        if initial is None: initial=signature
        assert signature == initial, 'Cross-case initial state/RGB differs'
    high = min(r['alpha'] for r in measured if r['success'])
    low = max(r['alpha'] for r in measured if not r['success'] and r['alpha'] < high)
    report=dict(world=p['world'],policy_seed=p['policy_seed'],rows=measured,
        smallest_tested_successful_alpha=high,nearest_tested_lower_failure=low,
        cross_case_initial_state_and_rgb_match=True,
        caveat='A tested bracket for this world and seed; no global monotonicity assumption.')
    original.save(root/'final_report.json',report)
    alpha_plot(root,p,measured,'alpha_completion_time')
    destination=Path('/mnt/afs/L202500703/robotdlss_exports')/f"world{p['world']}_pseed{p['policy_seed']}_fixed_alpha_20261218"
    assert not destination.exists()
    temporary=destination.with_name(destination.name+'.partial_'+str(os.getpid()))
    temporary.mkdir(parents=True)
    videos=[]
    for r in cases:
        source=root/'cases'/r['case']/'before_after.mp4'; target=temporary/(r['case']+'_before_after.mp4')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        assert digest == r['video']['sha256']
        shutil.copyfile(source,target)
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
        videos.append(dict(file=target.name,alpha=r['alpha'],sha256=digest))
    for name in ('comparison.json','paired_worlds.csv','raw_success_robotdlss_failure.csv','final_report.json',
                 'full100_comparison.png','alpha_completion_time.png'):
        shutil.copyfile(root/name,temporary/name)
    original.save(temporary/'manifest.json',dict(videos=videos,protocol=p))
    (temporary/'SHA256SUMS').write_text(''.join(v['sha256']+'  '+v['file']+'\n' for v in videos))
    (temporary/'README.txt').write_text('Fixed original sim RGB weight per episode.\n'
        'Video columns: top, left, right. Rows: original sim render, official RobotDLSS, actual blended policy input.\n'
        'Converted/policy frames are held until the next real observation.\n'
        '0% and 100% are reused completed evaluations, not new video runs.\n')
    temporary.rename(destination)
    original.save(root/'export_ready.json',dict(path=str(destination),videos=len(videos),source_and_copy_sha256_match=True))


def main(root,full,group):
    root.mkdir(parents=True,exist_ok=True)
    for name in ('workers','cases','claims','logs','commands'):
        (root/name).mkdir(exist_ok=True)
    (root/'workers'/group).mkdir()
    phase(root,group,'waiting_for_protocol')
    if group == 'coordinator': initialize(root,full)
    p=wait_json(root,root/'protocol.json')
    if p.get('no_regression'):
        phase(root,group,'complete_no_regression');return
    completed=[run_case(root,group,a) for a in PLAN[group]]
    original.save(root/'workers'/group/'coarse_done.json',dict(rows=completed))
    if group == 'coordinator':
        phase(root,group,'waiting_for_coarse_workers')
        for g in PLAN: wait_json(root,root/'workers'/g/'coarse_done.json')
        for _ in range(2): run_case(root,group,next_alpha(rows(root)))
        finish(root)
    phase(root,group,'complete')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--full-root',type=Path,required=True)
    parser.add_argument('--group',choices=PLAN,required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args();code=1
    try:
        if args.preflight_only:
            preflight(args.full_root);print('FOLLOWUP_PREFLIGHT_OK',flush=True)
        else: main(args.root,args.full_root,args.group)
        code=0
    except BaseException:
        if not args.preflight_only:
            (args.root/'workers'/args.group).mkdir(parents=True,exist_ok=True)
            original.save(args.root/'workers'/args.group/'error.json',dict(error=traceback.format_exc()))
            phase(args.root,args.group,'error',error=traceback.format_exc())
        raise
    finally:
        if not args.preflight_only:
            original.save(args.root/(args.group+'.exit_code'),code)
