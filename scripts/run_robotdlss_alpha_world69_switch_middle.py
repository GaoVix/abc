"""Fill earlier untested switch counts, including the gaps below N=16."""
import argparse
import socket
import traceback

from scripts import run_robotdlss_alpha_world69_switch as scheduled
from scripts.run_robotdlss_alpha_world69_switch_nodes import validate_plan


PLAN = {'late': (4,), 'node_a': (12,), 'node_b': (19,), 'node_c': (22, 28)}


def main(group):
    original = scheduled.BASE / 'switch_by_inference_20261217'
    tested = {row['initial_inferences'] for row in scheduled.read(original / 'results.json')}
    prior_roots = [scheduled.BASE / 'switch_late_inference_20261217'] + [
        scheduled.BASE / 'switch_extra_nodes_20261217' / name for name in ('node_a', 'node_b', 'node_c')]
    for root in prior_roots:
        completion = scheduled.read(root / 'finish_current_result.json')
        assert completion['stopped_after_current'] and completion['no_inference_relaunched']
        tested.update(row['initial_inferences'] for row in completion['rows'])
    validate_plan(PLAN, tested, scheduled.read(scheduled.PRIOR / 'receipt.json')['observations'])
    root = scheduled.BASE / 'switch_middle_20261217' / group
    root.parent.mkdir(exist_ok=True)
    root.mkdir(exist_ok=False)
    scheduled.ROOT = root
    scheduled.experiment.ROOT = root
    scheduled.experiment.ROWS.clear()
    scheduled.experiment.save(root / 'launch.json', scheduled.read(original / 'launch.json'))
    scheduled.experiment.save(root / 'protocol.json', dict(
        world=69, group=group, host=socket.gethostname(), plan=PLAN,
        initial_inferences=PLAN[group], initial_alpha=scheduled.LOW, alpha_after=scheduled.HIGH,
        convention='First N real inferences at LOW; inference N+1 at HIGH; warmup excluded.',
        unchanged='Checkpoint, seeds, policy settings, shadows and continuous RobotDLSS memory.',
        additional_repeats=False))
    for n in PLAN[group]:
        scheduled.run_case(n)
    scheduled.experiment.save(root / 'final_report.json', dict(rows=scheduled.experiment.ROWS,
        group=group, additional_repeats=False))
    scheduled.experiment.phase('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=PLAN, required=True)
    args = parser.parse_args()
    try:
        main(args.group)
    except BaseException:
        root = scheduled.BASE / 'switch_middle_20261217' / args.group
        if root.exists() and scheduled.experiment.ROOT == root:
            scheduled.experiment.phase('error', error=traceback.format_exc())
        raise
