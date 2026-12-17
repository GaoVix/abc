"""Interleave four untested switch counts between N=0 and N=16."""
import argparse
import socket
import traceback

from scripts import run_robotdlss_alpha_world69_switch as scheduled
from scripts.run_robotdlss_alpha_world69_switch_followup import completed_counts
from scripts.run_robotdlss_alpha_world69_switch_nodes import validate_plan


PLAN = {'late': (2,), 'node_a': (6,), 'node_b': (10,), 'node_c': (14,)}


def main(group):
    tested = completed_counts()
    for previous_group in ('node_a', 'node_b'):
        previous = scheduled.BASE / 'switch_after72_20261217' / previous_group
        assert previous.with_name(previous.name + '.exit_code').read_text().strip() == '0'
        tested.update(row['initial_inferences']
                      for row in scheduled.read(previous / 'final_report.json')['rows'])
    validate_plan(PLAN, tested, scheduled.read(scheduled.PRIOR / 'receipt.json')['observations'])
    root = scheduled.BASE / 'switch_lowgap_20261217' / group
    root.parent.mkdir(exist_ok=True)
    root.mkdir(exist_ok=False)
    scheduled.ROOT = root
    scheduled.experiment.ROOT = root
    scheduled.experiment.ROWS.clear()
    original = scheduled.BASE / 'switch_by_inference_20261217'
    scheduled.experiment.save(root / 'launch.json', scheduled.read(original / 'launch.json'))
    scheduled.experiment.save(root / 'protocol.json', dict(
        world=69, host=socket.gethostname(), group=group, plan=PLAN,
        initial_inferences=PLAN[group], initial_alpha=scheduled.LOW, alpha_after=scheduled.HIGH,
        previously_completed_N=sorted(tested), additional_repeats=False,
        convention='First N real inferences at LOW; inference N+1 at HIGH; warmup excluded.',
        unchanged='Checkpoint, seeds, policy settings, shadows and continuous RobotDLSS memory.'))
    for n in PLAN[group]:
        scheduled.run_case(n)
    scheduled.experiment.save(root / 'final_report.json', dict(
        rows=scheduled.experiment.ROWS, group=group, additional_repeats=False))
    scheduled.experiment.phase('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=PLAN, required=True)
    args = parser.parse_args()
    try:
        main(args.group)
    except BaseException:
        root = scheduled.BASE / 'switch_lowgap_20261217' / args.group
        if root.exists() and scheduled.experiment.ROOT == root:
            scheduled.experiment.phase('error', error=traceback.format_exc())
        raise
