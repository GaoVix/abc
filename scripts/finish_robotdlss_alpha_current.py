"""Finish and audit a held queue's existing probe, without rerunning inference."""
import argparse
import atexit
import os
from pathlib import Path
import signal
import time
import traceback

from scripts import run_robotdlss_alpha_world69_switch as scheduled


def parse_proc_stat(text):
    fields = text.rsplit(')', 1)[1].split()
    if len(fields) < 50:
        raise ValueError('Incomplete Linux process stat')
    return dict(state=fields[0], start_ticks=fields[19], wait_status=int(fields[49]))


def process_state(pid, start_ticks):
    try:
        result = parse_proc_stat(Path(f'/proc/{pid}/stat').read_text())
    except FileNotFoundError:
        return None
    if result['start_ticks'] != str(start_ticks):
        raise RuntimeError(f'Process {pid} was replaced; refusing to signal it')
    return result


def retire_controller(handoff):
    pid = handoff['controller_pid']
    state = process_state(pid, handoff['controller_start_ticks'])
    if state is None or state['state'] == 'Z':
        return
    if state['state'] != 'T':
        raise RuntimeError('Queue controller is no longer held')
    # Only the scheduler is signalled. Its native probe already finished.
    os.kill(pid, signal.SIGTERM)
    os.kill(pid, signal.SIGCONT)


def main(root):
    allowed = {scheduled.BASE / 'switch_late_inference_20261217'} | {
        scheduled.BASE / 'switch_extra_nodes_20261217' / group
        for group in ('node_a', 'node_b', 'node_c')}
    if root not in allowed:
        raise ValueError('Refusing to take over an unrelated job')
    handoff = scheduled.read(root / 'finish_current_handoff.json')
    assert handoff['case_at_stop'] == handoff['wanted_case']
    assert handoff['status_at_stop'] == 'running'
    assert handoff['native_rollout_was_not_signalled']
    controller = process_state(handoff['controller_pid'], handoff['controller_start_ticks'])
    assert controller and controller['state'] == 'T'
    pid = handoff['probe_pid']
    deadline = time.monotonic() + 7200
    while True:
        state = process_state(pid, handoff['probe_start_ticks'])
        if state is None:
            raise RuntimeError('Existing probe disappeared before its exit status was captured')
        if state['state'] == 'Z':
            code = os.waitstatus_to_exitcode(state['wait_status'])
            break
        if time.monotonic() > deadline:
            raise TimeoutError('Existing probe did not finish')
        time.sleep(1)
    scheduled.ROOT = root
    scheduled.experiment.ROOT = root
    existing = scheduled.read(root / 'results.json') if (root / 'results.json').exists() else []
    scheduled.experiment.ROWS.clear()
    scheduled.experiment.ROWS.extend(row for row in existing if row['case'] != handoff['wanted_case'])
    scheduled.experiment.phase('finalizing_current', case=handoff['wanted_case'])
    try:
        row = scheduled.experiment.finish_case(scheduled.LOW, handoff['wanted_case'], code)
        row = scheduled.finalize_scheduled_case(row, handoff['wanted_N'])
        report = dict(rows=scheduled.experiment.ROWS, stopped_after_current=True,
                      cancelled_N=handoff['cancelled_N'], no_inference_relaunched=True,
                      existing_probe_pid=pid, native_probe_exit_code=code)
        scheduled.experiment.save(root / 'final_report.json', report)
        scheduled.experiment.save(root / 'finish_current_result.json', report)
        scheduled.experiment.phase('complete', case=handoff['wanted_case'],
                                   stopped_after_current=True, cancelled_N=handoff['cancelled_N'])
        print('CURRENT_CASE_FINISHED', row['case'], row['success'], row['simulation_seconds'], flush=True)
    finally:
        retire_controller(handoff)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    prefix = Path(str(args.root) + '.finish_current')
    code = 1
    atexit.register(lambda: Path(str(prefix) + '.exit_code').write_text(str(code) + '\n'))
    try:
        main(args.root)
        code = 0
    except BaseException:
        traceback.print_exc()
        if scheduled.experiment.ROOT == args.root:
            scheduled.experiment.phase('error', error=traceback.format_exc())
    raise SystemExit(code)
