"""Extend the recorded world 69 sweep with the two explicitly requested weights."""
import json
from pathlib import Path
import shutil
import subprocess
import traceback

from scripts import run_robotdlss_alpha_world69 as experiment


BASE = experiment.ROOT
ROOT = BASE / 'refine_0p03125_0p015625'
CASES = ((0.03125, 'alpha_0p03125'), (0.015625, 'alpha_0p015625'))


def main():
    assert (BASE / 'experiment_retry.exit_code').read_text().strip() == '0'
    prior = json.loads((BASE / 'final_report.json').read_text())
    assert prior['world_index'] == 69 and prior['policy_seed'] == 186109139
    reference = json.loads((BASE / 'alpha_0p0625/result.json').read_text())['receipt']
    reference_config = json.loads((BASE / 'alpha_0p0625/effective_config.json').read_text())
    ROOT.mkdir(exist_ok=False)
    experiment.ROOT = ROOT
    experiment.ROWS.clear()
    shutil.copyfile(BASE / 'launch.json', ROOT / 'launch.json')
    experiment.save(ROOT / 'experiment_source.json', dict(
        git_commit=subprocess.check_output(['git', '-C', str(experiment.SOURCE),
                                            'rev-parse', 'HEAD'], text=True).strip(),
        parent_experiment=str(BASE), requested_sim_weights=[a for a, _ in CASES],
        same_checkpoint_seed_world_and_inference=True))
    for alpha, label in CASES:
        row = experiment.case(alpha, label)
        case = ROOT / label
        receipt = json.loads((case / 'result.json').read_text())['receipt']
        config = json.loads((case / 'effective_config.json').read_text())
        assert receipt['initial_hashes'] == reference['initial_hashes'], 'Historical reset changed'
        assert receipt['physics'] == reference['physics'], 'Historical physics changed'
        for key in ('output_dir',):
            config.pop(key, None)
        expected = {k: v for k, v in reference_config.items() if k != 'output_dir'}
        assert config == expected, 'Inference config changed beyond output directory'
        assert row['video_exit_code'] == 0, 'Video packaging failed'
        experiment.save(case / 'refinement_audit.json', dict(
            alpha_sim_weight=alpha, initial_state_matches_prior=True,
            physics_matches_prior=True, inference_config_matches_prior=True,
            video_packaged=True, continuous_memory_checked=True))
    rows = sorted(experiment.ROWS, key=lambda r: r['alpha'])
    experiment.save(ROOT / 'final_report.json', dict(world_index=69,
        policy_seed=186109139, alpha_definition='original sim RGB weight', rows=rows,
        parent_experiment=str(BASE),
        caveat='One closed-loop rollout at each requested weight; no global monotonic threshold is assumed.'))
    experiment.phase('complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if experiment.ROOT == ROOT and ROOT.exists():
            experiment.phase('error', error=traceback.format_exc())
        raise
