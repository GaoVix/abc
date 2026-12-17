"""Run additional late switch counts once each, using the existing protocol."""
import traceback

from scripts import run_robotdlss_alpha_world69_switch as scheduled


ROOT = scheduled.BASE / 'switch_late_inference_20261217'
COUNTS = (40, 48, 56, 64, 72, 74)


def main():
    original = scheduled.BASE / 'switch_by_inference_20261217'
    tested = {row['initial_inferences'] for row in scheduled.read(original / 'results.json')}
    observations = scheduled.read(scheduled.PRIOR / 'receipt.json')['observations']
    assert len(set(COUNTS)) == len(COUNTS)
    assert all(n not in tested and 0 < n < observations for n in COUNTS)
    manifest = scheduled.read(original / 'launch.json')
    ROOT.mkdir(exist_ok=False)
    scheduled.ROOT = ROOT
    scheduled.experiment.ROOT = ROOT
    scheduled.experiment.ROWS.clear()
    scheduled.experiment.save(ROOT / 'launch.json', manifest)
    scheduled.experiment.save(ROOT / 'protocol.json', dict(
        world=69, initial_alpha=scheduled.LOW, alpha_after=scheduled.HIGH,
        initial_inferences=COUNTS,
        convention='First N real inference observations at LOW; inference N+1 at HIGH; warmup excluded.',
        original_cases=str(original), references=str(scheduled.PRIOR),
        additional_repeats=False,
        unchanged='Checkpoint, seeds, policy settings, simulator, shadows and continuous RobotDLSS memory.',
        purpose='Check for later nonmonotonic failures; each requested count is run once.'))
    for n in COUNTS:
        scheduled.run_case(n)
    scheduled.experiment.save(ROOT / 'final_report.json', dict(
        rows=scheduled.experiment.ROWS, initial_inferences=COUNTS,
        additional_repeats=False,
        caveat='Single fixed world and seeds; only the tested N values are measured.'))
    scheduled.experiment.phase('complete')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if ROOT.exists() and scheduled.experiment.ROOT == ROOT:
            scheduled.experiment.phase('error', error=traceback.format_exc())
        raise
