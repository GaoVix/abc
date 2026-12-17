"""Run disjoint extra switch counts on independent single-GPU nodes."""
import argparse
import socket
import traceback

from scripts import run_robotdlss_alpha_world69_switch as scheduled
from scripts.run_robotdlss_alpha_world69_switch_late import COUNTS as RESERVED_LATE


PLAN = {'node_a': (36, 60), 'node_b': (44, 68), 'node_c': (52, 70)}


def validate_plan(plan, reserved, observations):
    counts = [n for group in plan.values() for n in group]
    if len(set(counts)) != len(counts):
        raise ValueError('A switch count was assigned to more than one node')
    if any(type(n) is not int or not 0 < n < observations for n in counts):
        raise ValueError('Every count must switch before the constant-LOW episode ends')
    if set(counts) & set(reserved):
        raise ValueError('A count duplicates a completed or already queued case')


def main(group):
    original = scheduled.BASE / 'switch_by_inference_20261217'
    reserved = set(RESERVED_LATE) | {
        row['initial_inferences'] for row in scheduled.read(original / 'results.json')}
    observations = scheduled.read(scheduled.PRIOR / 'receipt.json')['observations']
    validate_plan(PLAN, reserved, observations)
    root = scheduled.BASE / 'switch_extra_nodes_20261217' / group
    root.parent.mkdir(exist_ok=True)
    root.mkdir(exist_ok=False)
    scheduled.ROOT = root
    scheduled.experiment.ROOT = root
    scheduled.experiment.ROWS.clear()
    scheduled.experiment.save(root / 'launch.json', scheduled.read(original / 'launch.json'))
    scheduled.experiment.save(root / 'protocol.json', dict(
        world=69, host=socket.gethostname(), group=group, node_plan=PLAN,
        initial_alpha=scheduled.LOW, alpha_after=scheduled.HIGH,
        initial_inferences=PLAN[group], reserved_counts=sorted(reserved),
        convention='First N real inference observations at LOW; inference N+1 at HIGH; warmup excluded.',
        additional_repeats=False, references=str(scheduled.PRIOR),
        unchanged='Checkpoint, seeds, inference settings, simulator, shadows and continuous RobotDLSS memory.'))
    for n in PLAN[group]:
        scheduled.run_case(n)
    scheduled.experiment.save(root / 'final_report.json', dict(
        host=socket.gethostname(), group=group, rows=scheduled.experiment.ROWS,
        additional_repeats=False,
        caveat='Single fixed world and seeds; only the tested N values are measured.'))
    scheduled.experiment.phase('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=PLAN, required=True)
    args = parser.parse_args()
    try:
        main(args.group)
    except BaseException:
        root = scheduled.BASE / 'switch_extra_nodes_20261217' / args.group
        if root.exists() and scheduled.experiment.ROOT == root:
            scheduled.experiment.phase('error', error=traceback.format_exc())
        raise
