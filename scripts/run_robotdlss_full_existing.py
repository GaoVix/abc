"""Replay a seed's complete 100-world protocol, enabling official RobotDLSS."""
import argparse
import copy
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from scripts.run_robotdlss_alpha_policyseed import EXPECTED_RUNTIME, lines, read
from scripts.run_robotdlss_alpha_world69 import save


def compare_config(actual, saved):
    actual = copy.deepcopy(actual); saved = copy.deepcopy(saved)
    for d in (actual, saved):
        for key in ('output_dir', 'robotdlss', 'prefix_length'):
            d.pop(key, None)
        d.setdefault('world_indices', None)
    import json
    actual = json.loads(json.dumps(actual))
    saved = json.loads(json.dumps(saved))
    assert set(saved).issubset(actual), 'Historical config fields disappeared'
    assert all(actual[k] == v for k, v in saved.items()), 'Historical inference settings changed'
    assert actual['num_worlds'] == 100 and actual['world_indices'] is None
    assert actual['deterministic_inference'] and not actual['fast_inference']
    assert actual['parallel_worlds'] == 0 and actual['rtc']
    return True


def runtime_flags():
    import torch
    return dict(strict=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
        math_sdp=torch.backends.cuda.math_sdp_enabled())


def prepare(baseline, output, models):
    from abc_minimal.config import RobotDLSSConfig
    from scripts.render_real_only_cape_cases import replay_config

    historical = read(baseline)
    assert len(historical['worlds']) == 100
    cfg = replay_config(dict(config=historical['config'], checkpoint=historical['checkpoint'],
                             world=historical['worlds'][0]), output/'run', 0)
    cfg.world_indices = None
    cfg.robotdlss = RobotDLSSConfig(enabled=True, model=str(models/'model'), flux=str(models/'flux'),
        references=str(Path(__file__).resolve().parents[1]/'assets/robotdlss/dishrack'))
    assert compare_config(asdict(cfg), historical['config'])
    assert cfg.checkpoint == historical['checkpoint'] and cfg.policy_seed == 1412186067
    return cfg, historical


def run(baseline, output, models):
    from abc_minimal import eval_policy
    from abc_minimal.sim_env import SimTaskEnv

    cfg, historical = prepare(baseline, output, models)
    output.mkdir(parents=True, exist_ok=False)
    save(output/'config_audit.json', dict(baseline=str(baseline), checkpoint=cfg.checkpoint,
        policy_seed=cfg.policy_seed, full_100_worlds=True, matches_historical_config=True,
        intentional_changes=['robotdlss', 'output_dir'], prefix_length='Re-resolved by the original RTC code'))
    save(output/'requested_config.json', asdict(cfg))
    worlds = {w['world_seed']: w for w in historical['worlds']}
    checked = []
    original_reset = SimTaskEnv.reset

    def reset(self, seed, options=None):
        obs = original_reset(self, seed, options)
        expected = worlds[seed]
        assert eval_policy.jsonable(self.randomization) == expected['randomization']
        assert eval_policy.resolved_physics(self) == historical['resolved_physics']
        assert runtime_flags() == EXPECTED_RUNTIME
        checked.append(expected['world_index'])
        save(output/'progress_audit.json', dict(worlds_reset_checked=checked,
            latest_world=expected['world_index'], same_historical_scene=True,
            policy_runtime=runtime_flags()))
        return obs

    with patch.object(SimTaskEnv, 'reset', reset):
        summary = eval_policy.run_eval(cfg)
    assert [w['world_index'] for w in summary['worlds']] == list(range(100))
    assert compare_config(summary['config'], historical['config'])
    assert summary['config']['prefix_length'] == historical['config']['prefix_length']
    directories = sorted((output/'run/robotdlss').glob('episode_*_seed*'))
    assert len(directories) == 100
    for directory in directories:
        memory = lines(directory/'memory.jsonl')
        assert memory and memory[0]['previous_time_s'] is None
        for i, row in enumerate(memory):
            assert row['temporal'] and row['memory'] and row['anchor_time_s'] == 0
            if i:
                assert row['previous_time_s'] == memory[i-1]['time_s']
                assert all(row['generator_context'][c]['memory_supplied'] for c in ('top', 'left', 'right'))
    save(output/'final_audit.json', dict(worlds=100, scenes_checked=len(checked),
        config_matches=True, memory_reset_each_world=True, memory_continuous=True,
        policy_runtime=EXPECTED_RUNTIME))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--models', type=Path, default=Path('/data/abc_robotdlss_models'))
    parser.add_argument('--validate-only', action='store_true', help='Check the actual saved config without inference')
    args = parser.parse_args()
    if args.validate_only:
        cfg, _ = prepare(args.baseline, args.output, args.models)
        print('FULL100_CONFIG_MATCHES', cfg.policy_seed, cfg.checkpoint, flush=True)
    else:
        run(args.baseline, args.output, args.models)
