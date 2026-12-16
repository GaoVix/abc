"""Detached repeats of the two lower-weight cases, followed by exhaustive comparisons."""
import json
import shutil
import subprocess
import traceback

from scripts import run_robotdlss_alpha_world69 as experiment
from scripts.compare_robotdlss_alpha_repeats import compare

BASE = experiment.ROOT
PRIOR = BASE/'refine_0p03125_0p015625'
ROOT = BASE/'repeat_0p015625_0p03125_20261217'
CASES = ((.015625,'alpha_0p015625'),(.03125,'alpha_0p03125'))


def main():
    assert (BASE/'refinement.exit_code').read_text().strip() == '0'
    prior_status = json.loads((PRIOR/'experiment_status.json').read_text())
    assert prior_status['phase'] == 'complete'
    ROOT.mkdir(exist_ok=False)
    experiment.ROOT = ROOT
    experiment.ROWS.clear()
    manifest = json.loads((BASE/'launch.json').read_text())
    manifest['argv'].append('--record-actions')
    experiment.save(ROOT/'launch.json',manifest)
    experiment.save(ROOT/'experiment_source.json',dict(prior=str(PRIOR),
        git_commit=subprocess.check_output(['git','-C',str(experiment.SOURCE),'rev-parse','HEAD'],text=True).strip(),
        requested_sim_weights=[a for a,_ in CASES],changes='Additional read-only action/runtime recording only'))
    comparisons = []
    for alpha,label in CASES:
        row = experiment.case(alpha,label)
        assert row['video_exit_code'] == 0
        experiment.phase('comparing',alpha=alpha,case=label)
        report = compare(PRIOR/label,ROOT/label)
        comparisons.append(report)
        for name in ('before_after.mp4','poster.jpg'):
            shutil.copyfile(ROOT/label/name,BASE/f'repeat_{label}_{name}')
        experiment.save(ROOT/'comparisons.json',comparisons)
    experiment.save(ROOT/'final_report.json',dict(rows=experiment.ROWS,comparisons=comparisons,
        all_recorded_outputs_identical=all(r['full_recorded_reproduction'] for r in comparisons),
        caveat='One additional run per weight on the same system; matching recordings do not prove universal reproducibility.'))
    experiment.phase('complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if experiment.ROOT == ROOT and ROOT.exists():
            experiment.phase('error',error=traceback.format_exc())
        raise
