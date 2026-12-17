"""Pair complete native summaries; keep failed rollouts out of completion times."""
import csv
import math
import statistics
from pathlib import Path


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def world_metrics(world, dt, horizon_steps):
    steps = int(world['steps'])
    assert 0 < steps <= horizon_steps
    success = world['success']
    assert isinstance(success, bool)
    if not success:
        assert steps == horizon_steps, 'Failure ended before the native timeout'
    reward, peak = float(world['reward']), float(world['max_reward'])
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in (reward, peak))
    assert peak + 1e-7 >= reward
    samples = [float(c['reward']) for c in world['chunk_metrics']]
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in samples)
    return dict(success=success, final_reward=reward, max_reward=peak,
        mean_logged_chunk_reward=mean(samples), steps=steps,
        completion_seconds=steps*dt if success else None,
        completion_or_timeout_seconds=steps*dt,
        wall_seconds=float(world['wall_s']))


def aggregate(rows, domain):
    values = [r[domain] for r in rows]
    successful_times = [v['completion_seconds'] for v in values if v['success']]
    return dict(worlds=len(values), successes=sum(v['success'] for v in values),
        success_rate=mean(v['success'] for v in values),
        mean_final_reward=mean(v['final_reward'] for v in values),
        mean_max_reward=mean(v['max_reward'] for v in values),
        mean_logged_chunk_reward=mean(v['mean_logged_chunk_reward'] for v in values
                                      if v['mean_logged_chunk_reward'] is not None),
        mean_success_completion_seconds=mean(successful_times),
        median_success_completion_seconds=statistics.median(successful_times) if successful_times else None,
        mean_completion_or_timeout_seconds=mean(v['completion_or_timeout_seconds'] for v in values),
        mean_wall_seconds=mean(v['wall_seconds'] for v in values))


def compare(raw, dlss, expected_worlds=100):
    """Reject mismatched seeds/scenes before calculating any aggregate."""
    from scripts.run_robotdlss_full_existing import compare_config
    assert raw['checkpoint'] == dlss['checkpoint']
    assert raw['resolved_physics'] == dlss['resolved_physics']
    compare_config(dlss['config'], raw['config'])
    assert raw['config']['prefix_length'] == dlss['config']['prefix_length']
    keyed = []
    for summary in (raw, dlss):
        worlds = summary['worlds']
        assert len(worlds) == expected_worlds
        by_index = {w['world_index']: w for w in worlds}
        assert len(by_index) == len(worlds) and set(by_index) == set(range(expected_worlds))
        keyed.append(by_index)
    physics = raw['resolved_physics']
    dt = physics['physics_dt'] * physics['control_decimation']
    assert math.isfinite(dt) and dt > 0
    cfg = raw['config']; horizon_steps = cfg['num_chunks'] * cfg['execute_chunk_dim']
    rows = []
    for i in range(expected_worlds):
        a, b = (values[i] for values in keyed)
        assert a['world_seed'] == b['world_seed'] == cfg['seed'] + i
        assert a['randomization'] == b['randomization'], f'World {i}: scene changed'
        x, y = (world_metrics(w, dt, horizon_steps) for w in (a, b))
        row = dict(world=i, world_seed=a['world_seed'], policy_seed=cfg['policy_seed'],
            raw=x, robotdlss=y, final_reward_delta=y['final_reward']-x['final_reward'],
            completion_or_timeout_delta_seconds=y['completion_or_timeout_seconds']-x['completion_or_timeout_seconds'])
        rows.append(row)
    regressions = [r for r in rows if r['raw']['success'] and not r['robotdlss']['success']]
    improvements = [r for r in rows if not r['raw']['success'] and r['robotdlss']['success']]
    # First prefer almost no progress under DLSS; then a fast raw-sim success.
    regressions.sort(key=lambda r: (r['robotdlss']['max_reward'],
        r['robotdlss']['mean_logged_chunk_reward'] if r['robotdlss']['mean_logged_chunk_reward'] is not None else math.inf,
        r['raw']['completion_seconds'], r['world']))
    both = [r for r in rows if r['raw']['success'] and r['robotdlss']['success']]
    return dict(policy_seed=cfg['policy_seed'], checkpoint=raw['checkpoint'],
        worlds=expected_worlds, control_step_seconds=dt, timeout_seconds=horizon_steps*dt,
        raw=aggregate(rows, 'raw'), robotdlss=aggregate(rows, 'robotdlss'),
        paired_both_success=dict(worlds=len(both),
            raw_mean_completion_seconds=mean(r['raw']['completion_seconds'] for r in both),
            robotdlss_mean_completion_seconds=mean(r['robotdlss']['completion_seconds'] for r in both),
            mean_robotdlss_minus_raw_seconds=mean(r['robotdlss']['completion_seconds']-r['raw']['completion_seconds'] for r in both)),
        regressions=regressions, improvements=improvements, rows=rows,
        selection=regressions[0] if regressions else None,
        selection_rule='Among raw-success/DLSS-failure pairs, minimize DLSS peak reward, then mean logged chunk reward, then raw completion time.',
        time_definition='Simulation seconds. Failed rollouts have no completion time; they enter only completion-or-timeout statistics.',
        progress_definition='Arithmetic mean of logged chunk-end rewards per episode. Native success-ending chunks are not logged; this is not per-control-step reward AUC.')


def write_tables(root, report):
    fields = ['world', 'world_seed', 'policy_seed']
    metrics = ('success', 'final_reward', 'max_reward', 'mean_logged_chunk_reward',
               'completion_seconds', 'completion_or_timeout_seconds', 'wall_seconds')
    fields += [f'{domain}_{key}' for domain in ('raw', 'robotdlss') for key in metrics]
    fields += ['final_reward_delta', 'completion_or_timeout_delta_seconds']
    for name, rows in (('paired_worlds', report['rows']), ('raw_success_robotdlss_failure', report['regressions'])):
        with (Path(root)/(name+'.csv')).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                flat = {k: row[k] for k in fields if k in row}
                for domain in ('raw', 'robotdlss'):
                    flat.update({f'{domain}_{k}': row[domain][k] for k in metrics})
                writer.writerow(flat)
